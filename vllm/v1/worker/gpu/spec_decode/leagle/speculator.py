# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LEAGLE proposer for Model Runner V2 (CUDA and Ascend)."""

from collections.abc import Generator
from contextlib import contextmanager

import torch
from transformers import Qwen3Config

from vllm.compilation.backends import set_model_tag
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.v1.worker.gpu.spec_decode.leagle.context import LEagleContext
from vllm.v1.worker.gpu.spec_decode.leagle.execution import (
    LEagleExecution,
    LEagleExecutionOptions,
    LEagleOptimizedGraphRunner,
)
from vllm.v1.worker.gpu.spec_decode.leagle.graph import (
    LEagleGraphInputs,
    LEagleGraphRunner,
    NativeLEagleGraphBackend,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = init_logger(__name__)


def validate_leagle_runtime(config, *, validate_transfer=None):
    spec = config.speculative_config
    parallel = config.parallel_config
    model_config = config.model_config
    compilation = getattr(config, "compilation_config", None)
    mode = getattr(compilation, "cudagraph_mode", None)
    if model_config.enforce_eager:
        if getattr(spec, "enforce_eager", None) is False:
            raise ValueError("LEAGLE draft FULL requires target FULL capture enabled")
    else:
        if mode is None or not mode.has_full_cudagraphs():
            raise ValueError("LEAGLE requires eager execution or a FULL graph mode")
    if any(
        getattr(parallel, name, 1) != 1
        for name in (
            "pipeline_parallel_size",
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
        )
    ):
        raise ValueError("LEAGLE currently requires PP=DCP=PCP=1")
    if spec.draft_parallel_config.tensor_parallel_size != parallel.tensor_parallel_size:
        raise ValueError("LEAGLE requires draft TP to equal target TP")
    if getattr(parallel, "use_sequence_parallel_moe", False):
        raise ValueError("LEAGLE does not support sequence parallel target features")
    target = model_config.hf_config
    if target.model_type == "qwen3_5_moe":
        if model_config.architecture != "Qwen3_5MoeForConditionalGeneration":
            raise ValueError("LEAGLE requires the Qwen3.5 MoE generation architecture")
        if not getattr(model_config.multimodal_config, "language_model_only", False):
            raise ValueError(
                "LEAGLE with Qwen3.5 MoE requires language_model_only=True"
            )
        if not model_config.enforce_eager and mode.name != "FULL_DECODE_ONLY":
            raise ValueError(
                "LEAGLE with Qwen3.5 MoE requires cudagraph_mode=FULL_DECODE_ONLY "
                "for graph execution"
            )
        target = model_config.hf_text_config
    elif target.model_type != "qwen3":
        raise ValueError("LEAGLE supports Qwen3 and text-only Qwen3.5 MoE targets")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("LEAGLE requires --no-enable-prefix-caching")
    if getattr(config, "kv_transfer_config", None) is not None:
        if validate_transfer is None:
            raise ValueError("LEAGLE does not support remote KV transfer")
        validate_transfer(config)
    if getattr(config, "lora_config", None) is not None:
        raise ValueError("LEAGLE does not support target LoRA adapters")
    if getattr(config, "watermark_config", None) is not None:
        raise ValueError("LEAGLE does not support watermarking")
    if spec.draft_sample_method != "greedy":
        raise ValueError("LEAGLE currently requires draft_sample_method='greedy'")
    if spec.parallel_drafting or spec.enable_adaptive_verification:
        raise ValueError(
            "LEAGLE does not support parallel drafting or adaptive verification"
        )
    if spec.use_local_argmax_reduction:
        raise ValueError("LEAGLE does not support local argmax reduction")
    hf = spec.draft_model_config.hf_config
    if not hasattr(hf, "leagle_config"):
        raise ValueError("method='leagle' requires a LEAGLE speculators checkpoint")
    if spec.draft_model_config.quantization is not None:
        raise ValueError("LEAGLE draft quantization is not supported")
    decoder = Qwen3Config(**hf.leagle_config["transformer_layer_config"])
    if decoder.hidden_size != target.hidden_size:
        raise ValueError("LEAGLE draft and target hidden sizes must match")
    if decoder.vocab_size != target.vocab_size:
        raise ValueError("LEAGLE draft and target vocabularies must match")
    if max(hf.leagle_config["aux_hidden_state_layer_ids"]) >= target.num_hidden_layers:
        raise ValueError("LEAGLE auxiliary layers must precede the final target norm")


class LEagleSpeculator(DraftModelSpeculator):
    _in_pre_capture_warmup = False
    validate_transfer = None
    supports_rank_local_pd = False
    pd_context = None

    def __init__(self, vllm_config, device):
        validate_leagle_runtime(vllm_config, validate_transfer=self.validate_transfer)
        super().__init__(vllm_config, device)
        self.draft_attn_layer_names: set[str] = set()
        self.attn_groups = []
        self.full_draft = (
            not vllm_config.model_config.enforce_eager
            and self.speculative_config.enforce_eager is not True
        )
        self.graph_inputs = None
        self.graph_runner = None
        self.execution = None
        self.execution_options = LEagleExecutionOptions.from_config(
            self.speculative_config
        )
        self.context = LEagleContext(
            self.max_num_reqs,
            self.max_model_len,
            self.hidden_size,
            dtype=self.dtype,
            device=device,
        )

    def load_draft_model(self, target_model, target_attn_layer_names):
        draft_config = self.speculative_config.apply_draft_overrides(self.vllm_config)
        with set_model_tag("leagle"):
            return get_model(
                vllm_config=draft_config, model_config=self.draft_model_config
            )

    def load_model(self, target_model):
        self.model = self.load_draft_model(target_model, set()).eval()
        self.model.configure_output_head(
            enabled=getattr(self.speculative_config, "leagle_use_candidate_head", None),
            top_k=getattr(self.speculative_config, "leagle_candidate_top_k", None),
            rerank=getattr(self.speculative_config, "leagle_candidate_rerank", None),
        )
        self.configure_lm_head_quantization()
        if self.vllm_config.kv_transfer_config is not None:
            from vllm.v1.worker.gpu.spec_decode.leagle.pd import LEaglePDContext

            self.pd_context = LEaglePDContext.register(self.vllm_config, self.model)
            if self.pd_context.transfer_draft_kv and not self.supports_rank_local_pd:
                raise ValueError(
                    "LEAGLE PD draft KV requires an adapter with rank-local transfer"
                )
            self.cache_only_layer_names = {self.pd_context.layer.layer_name}
            self.draft_attn_layer_names.update(self.cache_only_layer_names)
        options = self.execution_options
        self.model.configure_inference(
            fused_projections=options.fused_projections,
            rms_norm=self.create_rmsnorm_impl() if options.fused_rmsnorm else None,
            add_rms_norm=(
                self.create_add_rmsnorm_impl() if options.fused_add_rmsnorm else None
            ),
            swiglu=(
                self.create_swiglu_impl()
                if options.fused_swiglu and options.fused_projections
                else None
            ),
            grouped_decode=self.full_draft and self.device.type == "npu",
        )
        if options.optimized_executor:
            self.execution = LEagleExecution(
                self.model,
                self.context,
                self.max_num_tokens,
                self.num_speculative_steps,
                options,
                dtype=self.dtype,
                device=self.device,
            )
            if options.share_prefix_kv or options.extra_context_buckets:
                logger.info(
                    "LEAGLE draft direct_prefix=%s, shared_workspace=%s, "
                    "direct_batch=%s, batch_buckets=%s, context_buckets=%s",
                    self.execution.direct_prefix,
                    self.execution.share_prefix_kv,
                    self.execution.batch_capacity
                    if self.execution.direct_prefix
                    else None,
                    self.execution.batch_buckets,
                    self.execution.context_buckets,
                )
        elif self.full_draft:
            self.graph_inputs = LEagleGraphInputs.allocate(
                self.model,
                self.max_model_len,
                self.max_num_tokens,
                dtype=self.dtype,
                device=self.device,
            )

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes,
    ):
        # LEAGLE owns dense per-round draft KV rather than paged attention layers.
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.target_input_buffers = target_input_buffers
        self.target_attn_groups = target_attn_groups
        if self.pd_context is not None:
            self.pd_context.bind(kv_cache_config, block_tables)

    def add_request(self, req_index, new_req_data):
        if self.pd_context is not None:
            self.pd_context.add_request(req_index, new_req_data, self.context)

    def init_cudagraph_manager(self, cudagraph_mode):
        if not self.full_draft:
            self.graph_runner = None
            return
        if not cudagraph_mode.has_full_cudagraphs():
            raise ValueError("Target backend disabled FULL graphs required by LEAGLE")
        if getattr(self, "execution", None) is not None:
            self.graph_runner = LEagleOptimizedGraphRunner(
                self.execution, self.create_graph_backend()
            )
            return
        if self.graph_inputs is None:
            raise RuntimeError("LEAGLE graph inputs must be allocated before profiling")
        self.graph_runner = LEagleGraphRunner(
            self.model,
            self.graph_inputs,
            self.num_speculative_steps,
            self.create_graph_backend(),
        )

    def create_graph_backend(self):
        if self.device.type != "cuda":
            raise ValueError("Use the Ascend LEAGLE speculator for NPU graph capture")
        backend = NativeLEagleGraphBackend(
            torch.cuda, self.device, torch.cuda.CUDAGraph
        )
        backend.tp_group = self.model.tp.group
        return backend

    def create_rmsnorm_impl(self):
        # Worker-only import keeps the CPU reference model independent of CUDA.
        from vllm import _custom_ops

        def rms_norm(hidden, weight, epsilon):
            flattened = hidden.reshape(-1, hidden.shape[-1]).contiguous()
            output = torch.empty_like(flattened)
            _custom_ops.rms_norm(output, flattened, weight, epsilon)
            return output.view_as(hidden)

        return rms_norm

    def create_add_rmsnorm_impl(self):
        return None

    def create_swiglu_impl(self):
        return None

    def configure_lm_head_quantization(self):
        if (
            getattr(self.speculative_config, "leagle_lm_head_quantization", None)
            is not None
        ):
            raise ValueError("LEAGLE W8A8 full head requires the Ascend speculator")

    def capture(self):
        if self.graph_runner is not None:
            self.graph_runner.capture()

    @contextmanager
    def pre_capture_warmup_context(self) -> Generator[None]:
        """Run synthetic proposals eagerly until the draft graphs are captured."""
        previous = self._in_pre_capture_warmup
        self._in_pre_capture_warmup = self.full_draft and (
            self.graph_runner is None or self.graph_runner.needs_capture()
        )
        try:
            yield
        finally:
            self._in_pre_capture_warmup = previous

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        count = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else num_speculative_tokens
        )
        self.draft_tokens.fill_(-1)
        result = self.draft_tokens[: input_batch.num_reqs]
        execution = getattr(self, "execution", None)
        if dummy_run:
            if (not skip_attn_for_dummy_run or is_profile) and count:
                if execution is not None:
                    execution.profile()
                elif getattr(self, "full_draft", False):
                    # Include both persistent inputs and graph-shaped operator
                    # workspace before the framework budgets target KV memory.
                    projected = self.model.project_context(self.graph_inputs.features)
                    self.model.propose_static(
                        self.graph_inputs.context,
                        self.graph_inputs.lengths,
                        self.graph_inputs.anchor,
                        self.num_speculative_steps,
                    )
                    del projected
                else:
                    length = max(1, self.max_model_len - count)
                    anchor = torch.zeros((1, 1), dtype=torch.long, device=self.device)
                    self.model.propose_context(
                        self.context.values[:1, :length], anchor, count
                    )
            return result
        if aux_hidden_states is None:
            raise ValueError("LEAGLE requires target auxiliary hidden states")
        layers = self.model.target_layer_ids
        capture_order = sorted(layers)
        if len(aux_hidden_states) != len(layers):
            raise ValueError("LEAGLE target feature count does not match checkpoint")
        full_draft = (
            getattr(self, "full_draft", False) and not self._in_pre_capture_warmup
        )
        pending = None
        if full_draft and execution is not None and execution.fast_dispatch:
            pending = execution.begin_verdicts(
                num_rejected, num_sampled, input_batch.positions
            )
        features = torch.cat(
            [aux_hidden_states[capture_order.index(layer)] for layer in layers], dim=-1
        )
        if execution is not None:
            if full_draft and self.graph_runner is None:
                raise RuntimeError("Optimized LEAGLE graph manager is not initialized")
            projected = execution.project(
                features,
                input_batch.positions,
                self.graph_runner if full_draft else None,
            )
        elif full_draft:
            if self.graph_runner is None:
                raise RuntimeError("LEAGLE FULL graph manager is not initialized")
            projected = self.graph_runner.project_context(features)
        else:
            projected = self.model.project_context(features)
        if pending is None:
            rejected = num_rejected.cpu().tolist()
            sampled = num_sampled.cpu().tolist()
            positions = input_batch.positions.cpu().tolist()
        else:
            # Wait for the copies, leaving the projection free to overlap
            # validation and construction of the next graph's inputs.
            ready, cpu_inputs = pending
            ready.synchronize()
            rejected, sampled, positions = (x.tolist() for x in cpu_inputs)
        active = []
        updates = []
        for row, req_id in enumerate(input_batch.req_ids):
            begin, end = map(int, input_batch.query_start_loc_np[row : row + 2])
            end -= rejected[row]
            if end <= begin:
                continue
            start = positions[begin]
            if positions[begin:end] != list(range(start, start + end - begin)):
                raise ValueError("LEAGLE requires contiguous target positions")
            slot = int(input_batch.idx_mapping_np[row])
            if execution is not None:
                updates.append((slot, req_id, start, begin, end))
            else:
                context = self.context.update(slot, req_id, start, projected[begin:end])
            if sampled[row] and count:
                if execution is not None:
                    active.append((row, slot))
                    continue
                anchor = last_sampled[slot : slot + 1, :1]
                tokens = (
                    self.graph_runner.propose(context, anchor, count)
                    if full_draft
                    else self.model.propose_context(context, anchor, count)
                )
                result[row, :count].copy_(tokens[0])
        if execution is not None:
            pd = self.pd_context
            if pd is not None and not pd.is_producer:
                pd.restore(updates, execution)
            execution.update_batch(updates, self.graph_runner if full_draft else None)
            if pd is not None and pd.is_producer:
                # Even K=0 chunked prefill must publish before finalize_step().
                pd.publish(updates, execution)
            return execution.propose(
                active,
                last_sampled,
                result,
                count,
                self.graph_runner if full_draft else None,
            )
        return result
