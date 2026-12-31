# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LEAGLE inference matching speculators.models.leagle checkpoints."""

from collections.abc import Iterable
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config
from transformers.activations import ACT2FN
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from vllm.v1.worker.gpu.spec_decode.leagle.config import LEagleSpeculatorConfig


class LEagleTP:
    """Use the serving TP group without importing distributed code on TP=1."""

    def __init__(self, group=None):
        self.group = group
        self.size = group.world_size if group is not None else 1
        self.rank = group.rank_in_group if group is not None else 0

    def sum(self, tensor):
        return self.group.all_reduce(tensor.contiguous()) if self.size > 1 else tensor

    def gather(self, tensor):
        return (
            self.group.all_gather(tensor.contiguous(), dim=-1)
            if self.size > 1
            else tensor
        )

    def broadcast(self, tensor):
        return self.group.broadcast(tensor, src=0) if self.size > 1 else tensor

    def vocab_rows(self, vocab):
        if self.size == 1:
            return vocab
        return ((vocab + self.size - 1) // self.size + 31) // 32 * 32


class LEagleColumnLinear(nn.Linear):
    def __init__(self, width, output, tp, *, bias=False, replicas=1, vocab=False):
        partitions = tp.size // replicas
        if not vocab and output % partitions:
            raise ValueError("LEAGLE projection size must divide TP partitions")
        local = tp.vocab_rows(output) if vocab else output // partitions
        super().__init__(width, local, bias=bias)
        start = (tp.rank // replicas) * local
        self._leagle_shards = {"weight": ((output, width), 0, start)}
        if bias:
            self._leagle_shards["bias"] = ((output,), 0, start)


class LEagleRowLinear(nn.Linear):
    def __init__(self, width, output, tp, *, bias=False):
        if width % tp.size:
            raise ValueError("LEAGLE row projection size must divide TP")
        super().__init__(width // tp.size, output, bias=bias)
        self.tp = tp
        self._leagle_shards = {
            "weight": ((output, width), 1, tp.rank * self.in_features)
        }

    def forward(self, hidden):
        if self.tp.size == 1:
            return F.linear(hidden, self.weight, self.bias)
        output = self.tp.sum(F.linear(hidden, self.weight))
        return output if self.bias is None else output + self.bias


class LEagleEmbedding(nn.Embedding):
    def __init__(self, vocab, width, tp, padding_idx):
        local = tp.vocab_rows(vocab)
        self.start = tp.rank * local
        local_padding = (
            padding_idx - self.start
            if padding_idx is not None
            and self.start <= padding_idx < self.start + local
            else None
        )
        super().__init__(local, width, padding_idx=local_padding)
        self.tp = tp
        self._leagle_shards = {"weight": ((vocab, width), 0, self.start)}

    def forward(self, ids):
        if self.tp.size == 1:
            return F.embedding(ids, self.weight, padding_idx=self.padding_idx)
        local = ids - self.start
        mask = (local >= 0) & (local < self.num_embeddings)
        values = F.embedding(local.clamp(0, self.num_embeddings - 1), self.weight)
        return self.tp.sum(torch.where(mask.unsqueeze(-1), values, 0))


class LEagleTPMLP(nn.Module):
    def __init__(self, config, tp):
        super().__init__()
        width, intermediate = config.hidden_size, config.intermediate_size
        self.gate_proj = LEagleColumnLinear(width, intermediate, tp)
        self.up_proj = LEagleColumnLinear(width, intermediate, tp)
        self.down_proj = LEagleRowLinear(intermediate, width, tp)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        return self.down_proj(
            self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden)
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos.unsqueeze(1) + _rotate_half(x) * sin.unsqueeze(1)


def _single_token_gqa(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    # Heads sharing one KV head also share one visibility mask. Use SDPA's
    # query length axis for these heads, leaving the cached K and V untouched.
    batch, heads, _, dim = query.shape
    kv_heads = key.size(1)
    groups = heads // kv_heads
    grouped = query.reshape(batch, kv_heads, groups, dim)
    shared_mask = mask.expand(-1, -1, groups, -1).contiguous()
    output = F.scaled_dot_product_attention(grouped, key, value, attn_mask=shared_mask)
    return output.reshape_as(query)


class LEagleForwardOutput(NamedTuple):
    hidden_states: torch.Tensor
    recurrent_state: torch.Tensor
    past_draft_kv: tuple


class LEagleRMSNorm(Qwen3RMSNorm):
    """Preserve training weight names while allowing a device fused kernel."""

    implementation = None
    add_implementation = None

    def forward(self, hidden_states):
        if self.implementation is None:
            return super().forward(hidden_states)
        return self.implementation(hidden_states, self.weight, self.variance_epsilon)

    def with_residual(self, hidden, update):
        if update is not None:
            if (
                self.add_implementation is not None
                and not torch.is_grad_enabled()
                and hidden.dtype == update.dtype == self.weight.dtype
            ):
                try:
                    return self.add_implementation(
                        hidden, update, self.weight, self.variance_epsilon
                    )
                except NotImplementedError:
                    pass
            hidden = hidden + update
        return hidden, self(hidden)


class LEagleCandidateHead(nn.Module):
    """Trained retrieval with an optional quantized vocabulary projection."""

    def __init__(self, width, vocab, rank, tp=None):
        super().__init__()
        tp = tp or LEagleTP()
        self.down_proj = nn.Linear(width, rank, bias=False)
        self.up_proj = LEagleColumnLinear(rank, vocab, tp, vocab=True)
        self.quantized_up = None

    def forward(self, hidden):
        reduced = self.down_proj(hidden)
        if self.quantized_up is not None:
            return self.quantized_up(reduced)
        return self.up_proj(reduced)


class LEagleStaticKV:
    def __init__(self, draft, attention):
        self.draft, self.attention = draft, attention

    @classmethod
    def allocate(cls, model, batch, capacity, tokens, *, device, dtype):
        def pair(layer, length):
            attn = layer.self_attn
            shape = (batch, attn.num_kv_heads, length, attn.head_dim)
            return tuple(
                torch.zeros(shape, device=device, dtype=dtype) for _ in range(2)
            )

        # Draft history follows logical visits in forward() order. The
        # combined prefix workspace is shared by visits to a physical layer.
        draft = tuple(
            pair(layer, tokens)
            for _ in range(model._stack_loops)
            for layer in model.layers
            for _ in range(model._attention_loops)
        )
        attention = tuple(pair(layer, capacity + tokens) for layer in model.layers)
        return cls(draft, attention)

    def view(self, batch, capacity, tokens):
        return LEagleStaticKV(
            tuple(tuple(t[:batch, :, :tokens] for t in pair) for pair in self.draft),
            tuple(
                tuple(t[:batch, :, : capacity + tokens] for t in pair)
                for pair in self.attention
            ),
        )

    def begin_round(self, context_kvs):
        if torch.is_grad_enabled():
            raise ValueError("Static draft KV is inference-only")
        for target, source in zip(self.attention, context_kvs):
            for destination, value in zip(target, source):
                destination[:, :, : value.shape[-2]].copy_(value)


class LEagleAttention(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int, tp=None):
        super().__init__()
        tp = tp or LEagleTP()
        self.head_dim = config.head_dim
        heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
        if (
            heads % tp.size
            or (kv_heads >= tp.size and kv_heads % tp.size)
            or (kv_heads < tp.size and tp.size % kv_heads)
        ):
            raise ValueError("LEAGLE attention heads are incompatible with TP")
        self.num_heads = heads // tp.size
        self.num_kv_heads = max(1, kv_heads // tp.size)
        self._grouped_decode = False
        self.qk_rope_impl = None
        width = config.hidden_size
        bias = config.attention_bias
        replicas = max(1, tp.size // kv_heads)
        self.q_proj = LEagleColumnLinear(width, heads * self.head_dim, tp, bias=bias)
        self.k_proj = LEagleColumnLinear(
            width, kv_heads * self.head_dim, tp, bias=bias, replicas=replicas
        )
        self.v_proj = LEagleColumnLinear(
            width, kv_heads * self.head_dim, tp, bias=bias, replicas=replicas
        )
        self.o_proj = LEagleRowLinear(heads * self.head_dim, width, tp, bias=bias)
        self.q_norm = LEagleRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = LEagleRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.register_buffer("_qkv_weight", None, persistent=False)
        self.register_buffer("_qkv_bias", None, persistent=False)
        self.register_buffer("_kv_weight", None, persistent=False)
        self.register_buffer("_kv_bias", None, persistent=False)
        self.sliding_window = (
            config.sliding_window
            if config.layer_types[layer_idx] == "sliding_attention"
            else None
        )

    def project_context(self, context, position_embeddings):
        shape = (*context.shape[:2], self.num_kv_heads, self.head_dim)
        if self._kv_weight is None:
            key, value = self.k_proj(context), self.v_proj(context)
        else:
            key, value = F.linear(context, self._kv_weight, self._kv_bias).chunk(2, -1)
        key = self.k_norm(key.view(shape)).transpose(1, 2)
        key = _rope(key, *position_embeddings)
        value = value.view(shape).transpose(1, 2)
        return key, value

    def forward(
        self,
        hidden,
        context_kv,
        position_embeddings,
        past_kv,
        mask,
        static_kv=None,
        draft_step=0,
    ):
        shape = (*hidden.shape[:2], -1, self.head_dim)
        if self._qkv_weight is None:
            query, key, value = (
                self.q_proj(hidden),
                self.k_proj(hidden),
                self.v_proj(hidden),
            )
        else:
            query, key, value = F.linear(
                hidden, self._qkv_weight, self._qkv_bias
            ).split(
                (
                    self.num_heads * self.head_dim,
                    self.num_kv_heads * self.head_dim,
                    self.num_kv_heads * self.head_dim,
                ),
                -1,
            )
        query = self.q_norm(query.view(shape)).transpose(1, 2)
        key = self.k_norm(key.view(shape)).transpose(1, 2)
        rotated = None
        if self.qk_rope_impl is not None and not torch.is_grad_enabled():
            rotated = self.qk_rope_impl(query, key, *position_embeddings)
        if rotated is None:
            query = _rope(query, *position_embeddings)
            key = _rope(key, *position_embeddings)
        else:
            query, key = rotated
        value = value.view(shape).transpose(1, 2)
        if callable(context_kv):
            output, present = context_kv(query, key, value, past_kv)
            return self.o_proj(output.reshape(*hidden.shape[:2], -1)), present
        if static_kv is not None:
            if torch.is_grad_enabled():
                raise ValueError("Static draft KV is inference-only")
            draft, workspace = static_kv
            capacity = context_kv[0].shape[-2]
            if draft is None:
                # A single visit owns the layer workspace for the entire rollout.
                for combined, current in zip(workspace, (key, value)):
                    start = capacity + draft_step
                    combined[:, :, start : start + 1].copy_(current)
                present = tuple(
                    t[:, :, capacity : capacity + draft_step + 1] for t in workspace
                )
            else:
                for storage, combined, current in zip(draft, workspace, (key, value)):
                    storage[:, :, draft_step : draft_step + 1].copy_(current)
                    combined[:, :, capacity : capacity + draft_step + 1].copy_(
                        storage[:, :, : draft_step + 1]
                    )
                present = tuple(t[:, :, : draft_step + 1] for t in draft)
            key, value = (t[:, :, : capacity + draft_step + 1] for t in workspace)
        else:
            if past_kv is not None:
                key = torch.cat((past_kv[0], key), dim=-2)
                value = torch.cat((past_kv[1], value), dim=-2)
            present = (key, value)
            key = torch.cat((context_kv[0], key), dim=-2)
            value = torch.cat((context_kv[1], value), dim=-2)
        groups = self.num_heads // self.num_kv_heads
        if (
            self._grouped_decode
            and query.dtype == torch.bfloat16
            and query.shape[2] == 1
            and not torch.is_grad_enabled()
            and groups > 1
            and mask is not None
            and mask.ndim == 4
            and mask.shape[1:3] == (1, 1)
        ):
            output = _single_token_gqa(query, key, value, mask)
        else:
            # Explicit repetition also supports backends without SDPA enable_gqa.
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
            output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return self.o_proj(
            output.transpose(1, 2).reshape(*hidden.shape[:2], -1)
        ), present


class LEagleDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int, tp=None, *, ffn_loops=1):
        super().__init__()
        tp = tp or LEagleTP()
        self.self_attn = LEagleAttention(config, layer_idx, tp)
        self.mlp = Qwen3MLP(config) if tp.size == 1 else LEagleTPMLP(config, tp)
        self.input_layernorm = LEagleRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = LEagleRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.ffn_loops = ffn_loops
        self.uses_swiglu = config.hidden_act == "silu"
        self.swiglu = None
        self.register_buffer("_gate_up_weight", None, persistent=False)

    def forward(
        self,
        hidden,
        context_kv,
        position_embeddings,
        past_kvs,
        mask,
        static_kv=None,
        draft_step=0,
    ):
        presents = []
        update = None
        for repeat, past in enumerate(past_kvs):
            hidden, normalized = self.input_layernorm.with_residual(hidden, update)
            attention_kv = None
            if static_kv is not None:
                draft, workspace = static_kv
                attention_kv = (None if draft is None else draft[repeat], workspace)
            update, present = self.self_attn(
                normalized,
                context_kv,
                position_embeddings,
                past,
                mask,
                attention_kv,
                draft_step,
            )
            presents.append(present)
        for _ in range(self.ffn_loops):
            hidden, normalized = self.post_attention_layernorm.with_residual(
                hidden, update
            )
            if self._gate_up_weight is None:
                update = self.mlp(normalized)
            else:
                gate_up = F.linear(normalized, self._gate_up_weight)
                if self.swiglu is not None and not torch.is_grad_enabled():
                    activated = self.swiglu(gate_up)
                else:
                    gate, up = gate_up.chunk(2, -1)
                    activated = self.mlp.act_fn(gate) * up
                update = self.mlp.down_proj(activated)
        return hidden + update, presents


class LEagleDraftModel(nn.Module):
    """Tensor-parallel drafter; physical decoder weights are shared by loops."""

    speculator_config_class = LEagleSpeculatorConfig

    def __init__(self, *, vllm_config, prefix: str = "", tp_group=None):
        super().__init__()
        size = getattr(
            getattr(vllm_config, "parallel_config", None), "tensor_parallel_size", 1
        )
        if size > 1 and tp_group is None:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
        self.tp = LEagleTP(tp_group)
        if self.tp.size != size:
            raise ValueError("LEAGLE draft TP must match the worker TP group")
        hf_config = vllm_config.speculative_config.draft_model_config.hf_config
        self._init_architecture(hf_config.leagle_config)

    def _init_architecture(self, config: dict) -> None:
        decoder = Qwen3Config(**config["transformer_layer_config"])
        self.target_layer_ids = config["aux_hidden_state_layer_ids"]
        self.num_loops = config["num_loops"]
        self.loop_mode = config.get("loop_mode", "full")
        if self.loop_mode not in ("full", "attn", "ffn"):
            raise ValueError(f"Unsupported LEAGLE loop_mode={self.loop_mode!r}")
        self._stack_loops = self.num_loops if self.loop_mode == "full" else 1
        self._attention_loops = self.num_loops if self.loop_mode == "attn" else 1
        self._single_attention_visit = self._stack_loops == self._attention_loops == 1
        ffn_loops = self.num_loops if self.loop_mode == "ffn" else 1
        self.norm_output = config["norm_output"]
        self.draft_vocab_size = config["draft_vocab_size"]
        self.target_vocab_size = decoder.vocab_size
        self.use_draft_vocab = self.draft_vocab_size != decoder.vocab_size
        if decoder.num_hidden_layers < 1 or self.num_loops < 1:
            raise ValueError("LEAGLE needs positive physical depth and loop count")
        if not 0 < self.draft_vocab_size <= decoder.vocab_size:
            raise ValueError("LEAGLE draft vocabulary must fit the target vocabulary")
        width, eps = decoder.hidden_size, decoder.rms_norm_eps
        self.embed_tokens = LEagleEmbedding(
            decoder.vocab_size, width, self.tp, decoder.pad_token_id
        )
        self.lm_head = LEagleColumnLinear(
            width, self.draft_vocab_size, self.tp, vocab=True
        )
        self.local_vocab_size = self.lm_head.out_features
        self.vocab_start = self.tp.rank * self.local_vocab_size
        self.quantized_lm_head = None
        candidate = config.get("candidate_head", False)
        if type(candidate) is not bool:
            raise ValueError("LEAGLE candidate_head must be a boolean")
        self.candidate_head = None
        self.candidate_head_enabled = candidate
        self.candidate_rerank = config.get("candidate_rerank", True)
        if type(self.candidate_rerank) is not bool:
            raise ValueError("LEAGLE candidate_rerank must be a boolean")
        self.candidate_top_k = config.get("candidate_head_top_k", 128)
        if candidate:
            rank = config.get("candidate_head_rank", 256)
            if type(rank) is not int or not 1 <= rank <= min(
                width, self.draft_vocab_size
            ):
                raise ValueError("LEAGLE candidate rank exceeds hidden/vocabulary size")
            self.candidate_head = LEagleCandidateHead(
                width, self.draft_vocab_size, rank, self.tp
            )
            self.configure_candidate_head()
        self.fc = nn.Linear(len(self.target_layer_ids) * width, width, bias=False)
        self.hidden_norm = LEagleRMSNorm(width, eps=eps)
        self.embed_norm = LEagleRMSNorm(width, eps=eps)
        self.state_norm = LEagleRMSNorm(width, eps=eps)
        self.input_fc = nn.Linear(2 * width, width, bias=False)
        self.layers = nn.ModuleList(
            LEagleDecoderLayer(decoder, i, self.tp, ffn_loops=ffn_loops)
            for i in range(decoder.num_hidden_layers)
        )
        self.norm = LEagleRMSNorm(width, eps=eps)
        rope = getattr(decoder, "rope_parameters", None)
        if rope and "sliding_attention" in rope:
            decoder.rope_parameters = rope["sliding_attention"]
        self.rotary_emb = Qwen3RotaryEmbedding(decoder)
        self.register_buffer(
            "d2t",
            torch.zeros(self.draft_vocab_size, dtype=torch.long)
            if self.use_draft_vocab
            else None,
        )

    @property
    def attention_depth(self) -> int:
        return len(self.layers) * self._stack_loops * self._attention_loops

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def compute_logits(self, hidden_states):
        if self.candidate_head_enabled:
            if not self.candidate_rerank:
                return self._coarse_logits(hidden_states)
            candidates, scores = self._candidate_scores(hidden_states)
            logits = hidden_states.new_full(
                (*hidden_states.shape[:-1], self.draft_vocab_size), -torch.inf
            )
            return logits.scatter_(-1, candidates, scores)
        if self.quantized_lm_head is not None:
            local = self.quantized_lm_head(hidden_states)
        else:
            local = self.lm_head(hidden_states)
        return (
            self.tp.gather(local)[..., : self.draft_vocab_size]
            if self.tp.size > 1
            else local
        )

    def set_quantized_lm_head(self, head, *, release_source=False):
        if self.quantized_lm_head is not None:
            raise ValueError(
                "Replacing LEAGLE quantized head requires restart and recapture"
            )
        if self.candidate_head_enabled:
            raise ValueError(
                "LEAGLE quantized full head cannot combine with candidate scoring"
            )
        if (
            head.hidden_size != self.lm_head.in_features
            or head.vocab_size != self.local_vocab_size
        ):
            raise ValueError("LEAGLE quantized head geometry mismatch")
        self.quantized_lm_head = head
        if release_source:
            self.lm_head = None

    def configure_output_head(self, *, enabled=None, top_k=None, rerank=None):
        if self.quantized_lm_head is not None or self.has_quantized_candidate_head:
            raise ValueError(
                "Changing LEAGLE quantized scoring requires restart and recapture"
            )
        self.configure_candidate_head(enabled, top_k, rerank)

    def configure_candidate_head(self, enabled=None, top_k=None, rerank=None):
        if self.has_quantized_candidate_head:
            raise ValueError("Changing quantized low-rank scoring requires restart")
        if enabled and self.quantized_lm_head is not None:
            raise ValueError(
                "LEAGLE candidate scoring cannot combine with quantized full head"
            )
        selected_enabled = self.candidate_head_enabled if enabled is None else enabled
        selected_rerank = self.candidate_rerank if rerank is None else rerank
        if rerank is True and not selected_enabled:
            raise ValueError("Candidate reranking requires an enabled candidate head")
        if top_k is not None and selected_enabled and not selected_rerank:
            raise ValueError("Candidate top_k requires candidate reranking")
        if enabled is not None:
            if enabled and self.candidate_head is None:
                raise ValueError("LEAGLE checkpoint has no trained candidate head")
            self.candidate_head_enabled = enabled
        if top_k is not None:
            if not self.candidate_head_enabled:
                raise ValueError(
                    "LEAGLE candidate top_k requires an enabled candidate head"
                )
            self.candidate_top_k = top_k
        self.candidate_rerank = selected_rerank
        if self.candidate_head_enabled and (
            type(self.candidate_top_k) is not int
            or not 1 <= self.candidate_top_k <= self.draft_vocab_size
        ):
            raise ValueError("LEAGLE candidate top_k must be in [1, draft_vocab_size]")

    @property
    def has_quantized_candidate_head(self):
        return (
            self.candidate_head is not None
            and self.candidate_head.quantized_up is not None
        )

    def set_quantized_candidate_head(self, head, *, release_source=False):
        if self.has_quantized_candidate_head:
            raise ValueError("Replacing quantized candidate head requires restart")
        candidate = self.candidate_head
        if candidate is None or not self.candidate_head_enabled:
            raise ValueError("Quantized candidate scoring requires a trained head")
        if self.quantized_lm_head is not None:
            raise ValueError(
                "Quantized candidate cannot combine with a quantized full head"
            )
        if (head.hidden_size, head.vocab_size) != (
            candidate.down_proj.out_features,
            self.local_vocab_size,
        ):
            raise ValueError("Quantized candidate head geometry mismatch")
        candidate.quantized_up = head
        if release_source:
            candidate.up_proj = None
            if not self.candidate_rerank:
                self.lm_head = None

    def _coarse_logits(self, hidden_states):
        local = self.candidate_head(hidden_states)
        return (
            self.tp.gather(local)[..., : self.draft_vocab_size]
            if self.tp.size > 1
            else local
        )

    def _candidate_scores(self, hidden_states):
        candidates = (
            self._coarse_logits(hidden_states)
            .topk(self.candidate_top_k, dim=-1, sorted=False)
            .indices
        )
        candidates = self.tp.broadcast(candidates)
        if self.tp.size == 1:
            rows = F.embedding(candidates, self.lm_head.weight)
            scores = torch.matmul(rows, hidden_states.unsqueeze(-1)).squeeze(-1)
            return candidates, scores
        local_ids = candidates - self.vocab_start
        owned = (local_ids >= 0) & (local_ids < self.local_vocab_size)
        rows = F.embedding(
            local_ids.clamp(0, self.local_vocab_size - 1), self.lm_head.weight
        )
        scores = torch.matmul(rows, hidden_states.unsqueeze(-1)).squeeze(-1)
        scores = self.tp.sum(torch.where(owned, scores, 0))
        return candidates, scores

    def select_greedy_token(self, hidden_states):
        if not self.candidate_head_enabled or not self.candidate_rerank:
            return self.compute_logits(hidden_states).argmax(-1)
        candidates, scores = self._candidate_scores(hidden_states)
        maximum = scores.max(dim=-1, keepdim=True).values
        winners = (scores == maximum) | (torch.isnan(scores) & torch.isnan(maximum))
        # Match argmax of dense scattered logits, including unsorted Top-K ties.
        token = torch.where(winners, candidates, self.draft_vocab_size).min(-1).values
        return torch.where(torch.isneginf(maximum.squeeze(-1)), 0, token)

    def forward(
        self,
        input_ids,
        positions,
        *,
        hidden_states,
        context_kvs,
        attention_masks,
        past_draft_kv=None,
        static_kv=None,
        draft_step=0,
        position_embeddings=None,
    ) -> LEagleForwardOutput:
        """Advance one draft token through every shared decoder loop.

        Args:
            input_ids: Known target-vocabulary token IDs, shaped [B, 1].
            positions: Absolute token positions, shaped [B, 1].
            hidden_states: Previous recurrent state, shaped [B, 1, H].
            context_kvs: Immutable target K/V pair or paged attention
                callback per physical layer.
            attention_masks: SDPA mask per attention window, including None
                for full attention. Padding and trajectory visibility are
                supplied by the caller rather than inferred from tensor values.
            past_draft_kv: Draft K/V per attention call, or None on
                the first step. Inputs are never modified in place.
            static_kv: Optional mutable inference workspace, separate from
                the immutable tuple-cache API.
            draft_step: Current token offset within that inference workspace.
            position_embeddings: Optional precomputed RoPE cos/sin for this token.

        Returns:
            Normalized hidden states for compute_logits, next recurrent state,
            and updated draft K/V. Sampling remains the caller's responsibility.

        """
        if len(context_kvs) != len(self.layers):
            raise ValueError("LEAGLE requires one context K/V pair per physical layer")
        if past_draft_kv is None:
            past_draft_kv = (None,) * self.attention_depth
        elif len(past_draft_kv) != self.attention_depth:
            raise ValueError("LEAGLE requires one draft K/V pair per attention call")
        hidden = self.input_fc(
            torch.cat(
                (
                    self.embed_norm(self.embed_input_ids(input_ids)),
                    self.state_norm(hidden_states),
                ),
                dim=-1,
            )
        )
        rope = position_embeddings
        if rope is None:
            rope = self.rotary_emb(hidden, positions)
        next_kv = []
        for _ in range(self._stack_loops):
            for index, layer in enumerate(self.layers):
                visits = slice(len(next_kv), len(next_kv) + self._attention_loops)
                hidden, present = layer(
                    hidden,
                    context_kvs[index],
                    rope,
                    past_draft_kv[visits],
                    attention_masks[layer.self_attn.sliding_window],
                    None
                    if static_kv is None
                    else (
                        None
                        if self._single_attention_visit
                        else static_kv.draft[visits],
                        static_kv.attention[index],
                    ),
                    draft_step,
                )
                next_kv.extend(present)
        normalized = self.norm(hidden)
        return LEagleForwardOutput(
            normalized, normalized if self.norm_output else hidden, tuple(next_kv)
        )

    def project_context(self, features):
        return self.hidden_norm(self.fc(features))

    @torch.no_grad()
    def configure_inference(
        self,
        *,
        fused_projections=False,
        rms_norm=None,
        add_rms_norm=None,
        swiglu=None,
        grouped_decode=False,
    ):
        self._fused_projections = fused_projections
        for layer in self.layers:
            attention = layer.self_attn
            attention._grouped_decode = grouped_decode
            layer.swiglu = swiglu if layer.uses_swiglu else None
            if fused_projections:
                projections = (attention.q_proj, attention.k_proj, attention.v_proj)
                attention._qkv_weight = torch.cat([p.weight for p in projections])
                attention._kv_weight = torch.cat([p.weight for p in projections[1:]])
                attention._qkv_bias = (
                    torch.cat([p.bias for p in projections])
                    if projections[0].bias is not None
                    else None
                )
                attention._kv_bias = (
                    torch.cat([p.bias for p in projections[1:]])
                    if projections[0].bias is not None
                    else None
                )
                layer._gate_up_weight = torch.cat(
                    (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight)
                )
            else:
                attention._qkv_weight = attention._kv_weight = None
                attention._qkv_bias = attention._kv_bias = None
                layer._gate_up_weight = None
        for module in self.modules():
            if isinstance(module, LEagleRMSNorm):
                module.implementation = rms_norm
                module.add_implementation = add_rms_norm

    def prepare_context_kv(self, context, positions):
        rope = self.rotary_emb(context, positions)
        return tuple(
            layer.self_attn.project_context(context, rope) for layer in self.layers
        )

    def allocate_static_kv(self, batch, capacity, tokens, *, dtype, device):
        return LEagleStaticKV.allocate(
            self, batch, capacity, tokens, dtype=dtype, device=device
        )

    @torch.inference_mode()
    def propose_cached(
        self,
        state,
        context_kvs,
        lengths,
        anchor,
        num_tokens,
        workspace=None,
        *,
        prefix_in_workspace=False,
        paged=None,
    ):
        """Batched rollout from projected target KV; synthetic KV is never promoted."""
        if len(context_kvs) != len(self.layers):
            raise ValueError("LEAGLE requires one context K/V pair per physical layer")
        batch = state.shape[0]
        capacity = 0 if paged is not None else context_kvs[0][0].shape[-2]
        positions = (
            None
            if paged is not None
            else torch.arange(capacity, device=state.device)[None]
        )
        context_positions = {}
        cropped_kvs = []
        for layer, (key, value) in zip(
            self.layers, context_kvs if paged is None else ()
        ):
            assert positions is not None
            window = layer.self_attn.sliding_window
            if window not in context_positions:
                context_positions[window] = (
                    lengths[:, None] - window + positions[:, :window]
                    if window is not None and 0 < window < capacity
                    else positions.expand(batch, -1)
                )
            prefix = context_positions[window]
            if prefix.shape[-1] < capacity:
                indices = prefix.clamp_min(0)[:, None, :, None].expand(
                    -1, key.size(1), -1, key.size(-1)
                )
                key, value = key.gather(-2, indices), value.gather(-2, indices)
            cropped_kvs.append((key, value))
        visible_context = {
            window: (prefix >= 0) & (prefix < lengths[:, None])
            for window, prefix in context_positions.items()
        }
        query_positions = lengths[:, None] + torch.arange(
            num_tokens, device=state.device
        )
        rope = (
            self.rotary_emb(state, query_positions) if self._has_static_rope() else None
        )
        token, caches = anchor.long(), None
        proposals = []
        # A full-attention head sees the same prefix at every draft step.
        # Slice off future draft tokens. Sliding windows still move per step.
        full_mask = None
        if None in visible_context and all(
            layer.self_attn._grouped_decode
            for layer in self.layers
            if layer.self_attn.sliding_window is None
        ):
            full_mask = torch.cat(
                (
                    visible_context[None],
                    torch.ones_like(query_positions, dtype=torch.bool),
                ),
                dim=-1,
            )[:, None, None, :]
        if workspace is not None and not prefix_in_workspace:
            workspace.begin_round(cropped_kvs)
        for step in range(num_tokens):
            query = query_positions[:, step : step + 1]
            draft_positions = query_positions[:, : step + 1]
            masks: dict[int | None, torch.Tensor] = {}
            for window, prefix in context_positions.items():
                if window is None and full_mask is not None:
                    masks[window] = full_mask[..., : capacity + step + 1]
                    continue
                prefix_mask = visible_context[window]
                if window is None:
                    draft_mask = torch.ones_like(draft_positions, dtype=torch.bool)
                else:
                    prefix_mask = prefix_mask & (prefix > query - window)
                    draft_mask = draft_positions > query - window
                masks[window] = torch.cat((prefix_mask, draft_mask), -1)[:, None, None]
            if paged is not None:
                cropped_kvs = paged(step)
                masks[None] = None
            output = self(
                token,
                query,
                hidden_states=state,
                context_kvs=cropped_kvs,
                attention_masks=masks,
                past_draft_kv=caches,
                static_kv=workspace,
                draft_step=step,
                position_embeddings=(
                    None if rope is None else tuple(t[:, step : step + 1] for t in rope)
                ),
            )
            token = self.select_greedy_token(output.hidden_states)
            if self.use_draft_vocab:
                token = token + self.d2t[token]
            state, caches = output.recurrent_state, output.past_draft_kv
            proposals.append(token)
        return torch.cat(proposals, 1)

    def _has_static_rope(self):
        rope_type = self.rotary_emb.rope_type
        return "dynamic" not in rope_type and rope_type != "longrope"

    def validate_static_rollout(self):
        if not self._has_static_rope():
            raise ValueError(
                "LEAGLE cached/FULL execution requires RoPE "
                "without runtime cache resizing"
            )

    @torch.inference_mode()
    def propose_static(self, context, context_lengths, anchor_token, num_tokens: int):
        """Fixed-shape rollout for FULL capture; lengths remain device tensors.

        Context padding may contain stale rejected features. It is excluded at
        every logical depth, including sliding attention. Draft KV is rebuilt
        inside each replay and never carries state between proposal rounds.
        """
        batch, capacity, width = context.shape
        positions = torch.arange(capacity, device=context.device)[None].expand(
            batch, -1
        )
        context_rope = self.rotary_emb(context, positions)
        context_kvs = [
            layer.self_attn.project_context(context, context_rope)
            for layer in self.layers
        ]
        state_index = (context_lengths - 1).view(batch, 1, 1).expand(-1, 1, width)
        state = context.gather(1, state_index)
        token = anchor_token.long()
        caches = None
        proposals = []
        context_visible = positions < context_lengths[:, None]
        for step in range(num_tokens):
            query_position = context_lengths[:, None] + step
            draft_positions = (
                context_lengths[:, None]
                + torch.arange(step + 1, device=context.device)[None]
            )
            key_positions = torch.cat((positions, draft_positions), dim=-1)
            visible = torch.cat(
                (
                    context_visible,
                    torch.ones(
                        (batch, step + 1), dtype=torch.bool, device=context.device
                    ),
                ),
                dim=-1,
            )
            masks = {}
            for layer in self.layers:
                window = layer.self_attn.sliding_window
                mask = visible
                if window is not None:
                    mask = mask & (key_positions > query_position - window)
                masks[window] = mask[:, None, None, :]
            output = self(
                token,
                query_position,
                hidden_states=state,
                context_kvs=context_kvs,
                attention_masks=masks,
                past_draft_kv=caches,
            )
            token = self.select_greedy_token(output.hidden_states)
            if self.use_draft_vocab:
                token = token + self.d2t[token]
            state, caches = output.recurrent_state, output.past_draft_kv
            proposals.append(token)
        return torch.cat(proposals, dim=1)

    @torch.inference_mode()
    def propose_context(self, context, anchor_token, num_tokens: int):
        """Return greedy target-vocabulary tokens from one verified prefix."""
        if context.shape[1] == 0 or num_tokens < 1:
            raise ValueError(
                "LEAGLE requires a nonempty prefix and positive draft length"
            )
        positions = torch.arange(context.shape[1], device=context.device)[None]
        context_rope = self.rotary_emb(context, positions)
        # Context is immutable across tokens and loops; project it once per layer.
        context_kvs = [
            layer.self_attn.project_context(context, context_rope)
            for layer in self.layers
        ]
        caches = None
        state, token = context[:, -1:], anchor_token.long()
        proposals = []
        for step in range(num_tokens):
            query_position = positions[:, -1:] + 1 + step
            key_positions = torch.arange(
                context.shape[1] + step + 1, device=context.device
            )
            masks = {}
            for layer in self.layers:
                window = layer.self_attn.sliding_window
                masks[window] = (
                    None
                    if window is None
                    else (key_positions > query_position[..., None] - window).unsqueeze(
                        1
                    )
                )
            output = self(
                token,
                query_position,
                hidden_states=state,
                context_kvs=context_kvs,
                attention_masks=masks,
                past_draft_kv=caches,
            )
            token = self.select_greedy_token(output.hidden_states)
            if self.use_draft_vocab:
                token = token + self.d2t[token]
            state, caches = output.recurrent_state, output.past_draft_kv
            proposals.append(token)
        return torch.cat(proposals, dim=1)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load exact training names and reject incomplete inference checkpoints."""
        if self.quantized_lm_head is not None or self.has_quantized_candidate_head:
            raise ValueError(
                "Reloading a quantized LEAGLE head requires restart and recapture"
            )
        tensors = dict(self.named_parameters())
        shards = {
            f"{name}.{parameter}": spec
            for name, module in self.named_modules()
            for parameter, spec in getattr(module, "_leagle_shards", {}).items()
        }
        if self.d2t is not None:
            tensors["d2t"] = self.d2t
        loaded = set()
        for name, value in weights:
            if name == "t2d" or name.startswith(
                ("verifier_norm.", "verifier_lm_head.")
            ):
                continue
            if name not in tensors:
                raise ValueError(f"Unexpected LEAGLE checkpoint tensor: {name}")
            target = tensors[name]
            spec = shards.get(name)
            expected = spec[0] if spec is not None else target.shape
            if tuple(value.shape) != tuple(expected):
                raise ValueError(f"LEAGLE shape mismatch for {name}: {value.shape}")
            with torch.no_grad():
                if spec is None:
                    target.copy_(value)
                else:
                    _, dim, start = spec
                    count = max(0, min(target.shape[dim], value.shape[dim] - start))
                    target.zero_()
                    if count:
                        target.narrow(dim, 0, count).copy_(
                            value.narrow(dim, start, count)
                        )
            loaded.add(name)
        missing = tensors.keys() - loaded
        if missing:
            raise ValueError(f"Missing LEAGLE checkpoint tensors: {sorted(missing)}")
        if self.candidate_head is not None:
            for parameter in self.candidate_head.parameters():
                if not torch.isfinite(parameter).all():
                    raise ValueError("LEAGLE candidate head weights must be finite")
        if self.d2t is not None:
            ids = torch.arange(self.draft_vocab_size, device=self.d2t.device) + self.d2t
            if (
                (ids < 0).any()
                or (ids >= self.target_vocab_size).any()
                or ids.unique().numel() != self.draft_vocab_size
            ):
                raise ValueError("Invalid LEAGLE draft-to-target vocabulary mapping")
        if getattr(self, "_fused_projections", False):
            implementation = self.norm.implementation
            self.configure_inference(
                fused_projections=True,
                rms_norm=implementation,
                add_rms_norm=self.norm.add_implementation,
                swiglu=self.layers[0].swiglu,
                grouped_decode=self.layers[0].self_attn._grouped_decode,
            )
        return loaded & dict(self.named_parameters()).keys()
