# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transfer LEAGLE draft KV or projected target features in a paged cache."""

import hashlib

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Bound the size of each page gather independently of the prompt length.
_RESTORE_CHUNK_BYTES = 16 * 1024 * 1024


def _weight_bytes(weight):
    return weight.detach().cpu().contiguous().view(torch.uint8).numpy()


def _draft_kv_layout(model, signature):
    """Fingerprint all shards once at load, keeping layer names equal across TP."""
    rope = model.rotary_emb
    signature.update(str((rope.rope_type, float(rope.attention_scaling))).encode())
    signature.update(_weight_bytes(rope.inv_freq))
    width = 0
    for layer in model.layers:
        attn = layer.self_attn
        width += 2 * attn.num_kv_heads * attn.head_dim
        geometry = attn.num_kv_heads, attn.head_dim, attn.k_norm.variance_epsilon
        signature.update(str(geometry).encode())
        for module in (attn.k_proj, attn.v_proj, attn.k_norm):
            for weight in module.parameters():
                signature.update(_weight_bytes(weight))
    if model.tp.size > 1:
        # Only the digests participate in a collective. KV stays rank local.
        digest = torch.tensor(
            list(signature.digest()), dtype=torch.int32, device=model.fc.weight.device
        )
        signature = hashlib.sha256(_weight_bytes(model.tp.gather(digest)))
    return width, signature.hexdigest()


class LEaglePDContext:
    """A cache-only layer. The target and draft attention never attend to it."""

    @classmethod
    def register(cls, config, model):
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.models.extract_hidden_states import (
            CacheOnlyAttentionLayer,
        )

        transfer = config.kv_transfer_config
        extra = transfer.kv_connector_extra_config or {}
        direct = extra.get("leagle_transfer_draft_kv", True)
        if not isinstance(direct, bool):
            raise ValueError("LEAGLE PD leagle_transfer_draft_kv must be a boolean")
        # Mooncake matches layers by name. Keep the original wire name for
        # projected features and distinguish packed KV even at identical width.
        signature = hashlib.sha256()
        signature.update(str(tuple(model.target_layer_ids)).encode())
        signature.update(str(model.hidden_norm.variance_epsilon).encode())
        for weight in (model.fc.weight, model.hidden_norm.weight):
            signature.update(_weight_bytes(weight))
        index = config.model_config.hf_text_config.num_hidden_layers
        tp = config.parallel_config.tensor_parallel_size
        if direct:
            width, digest = _draft_kv_layout(model, signature)
            payload = f"draft_kv_v1_tp{tp}_{digest}"
        else:
            width = model.fc.out_features
            payload = f"context_tp{tp}_{signature.hexdigest()}"
        with set_current_vllm_config(config):
            layer = CacheOnlyAttentionLayer(
                num_heads=1,
                head_size=width,
                prefix=f"leagle.layers.{index}.{payload}",
                tp_replicated=not direct,
            )
        layer.is_draft_layer = True
        return cls(layer, is_producer=transfer.is_kv_producer, transfer_draft_kv=direct)

    def __init__(self, layer, *, is_producer: bool, transfer_draft_kv: bool = False):
        self.layer = layer
        self.is_producer = is_producer
        self.transfer_draft_kv = transfer_draft_kv
        self.pending: dict[int, tuple[str, int]] = {}

    def bind(self, kv_cache_config, block_tables):
        # Hybrid cache planning may shrink this layer's block size. Its tensor
        # is bound later by init_kv_cache, and can change after profiling.
        self.pending.clear()
        for i, group in enumerate(kv_cache_config.kv_cache_groups):
            if self.layer.layer_name in group.layer_names:
                if not getattr(group, "enable_kv_transfer", True):
                    raise RuntimeError("LEAGLE PD context group must be transferable")
                if block_tables.block_sizes[i] != group.block_size:
                    raise RuntimeError("LEAGLE PD block table size mismatch")
                self.group = i
                self.block_size = group.block_size
                self.tables = block_tables
                return
        raise RuntimeError("LEAGLE PD context layer is missing from KV cache groups")

    def add_request(self, slot, request, context):
        # A resumed request may reuse its old slot and even its old request ID.
        self.pending.pop(slot, None)
        context.request_ids[slot] = None
        context.lengths[slot] = 0
        length = request.num_computed_tokens
        if not length or getattr(self.tables, "redirect_writes_to_null_block", False):
            return
        if self.is_producer or not 0 < length <= context.values.size(1):
            raise RuntimeError("Unexpected computed prefix for LEAGLE PD request")
        extra = getattr(request.sampling_params, "extra_args", None) or {}
        if (extra.get("kv_transfer_params") or {}).get("do_virtual"):
            raise RuntimeError("LEAGLE PD requires a real prefix transfer")
        # Validate scheduler-owned CPU indices before they are uploaded. Block
        # zero is the null block. The actual data is read only after KV loading.
        count = (length + self.block_size - 1) // self.block_size
        blocks = request.packed_block_ids[self.group][:count]
        if (
            len(blocks) != count
            or min(blocks) <= 0
            or max(blocks) >= self.layer.kv_cache.size(0)
        ):
            raise RuntimeError("LEAGLE PD is missing transferred prefix blocks")
        self.pending[slot] = request.req_id, length

    def _table(self, slot, end):
        if end > self.tables.num_blocks.np[self.group, slot] * self.block_size:
            raise RuntimeError("LEAGLE PD prefix exceeds allocated blocks")
        return self.tables.block_tables[self.group].gpu[slot]

    def _indices(self, slot, start, end):
        table = self._table(slot, end)
        positions = torch.arange(start, end, device=table.device)
        blocks = table.index_select(0, positions // self.block_size).long()
        return positions, blocks, positions % self.block_size

    def _pages(self, execution):
        reference = execution.projected
        width = reference.size(-1)
        if self.transfer_draft_kv:
            width = sum(
                t.size(1) * t.size(-1) for pair in execution.prefix_kv for t in pair
            )
            if not width:
                raise RuntimeError("LEAGLE PD draft KV requires context KV reuse")
        cache = self.layer.kv_cache
        if (
            cache.shape[1:] != (1, self.block_size, width)
            or cache.dtype != reference.dtype
            or cache.device != reference.device
        ):
            raise RuntimeError("Incompatible LEAGLE PD hidden-state cache layout")
        # The outer page stride may include padding. Never flatten across pages.
        return cache[:, 0]

    def publish(self, updates, execution):
        if not updates or getattr(self.tables, "redirect_writes_to_null_block", False):
            return
        pages = self._pages(execution)
        for slot, _, start, begin, end in updates:
            _, blocks, offsets = self._indices(slot, start, start + end - begin)
            if self.transfer_draft_kv:
                # One K,V pair per physical layer, independent of loop count.
                # new_kv already holds normalized, RoPE-rotated keys.
                rows = torch.cat(
                    [
                        t[0, :, begin:end].transpose(0, 1).flatten(1)
                        for pair in execution.new_kv
                        for t in pair
                    ],
                    dim=-1,
                )
            else:
                rows = execution.projected[begin:end]
            pages[blocks, offsets] = rows

    def _restore_kv(self, pages, slot, length, prefix_kv):
        table = self._table(slot, length)
        block_size = self.block_size
        count = (length + block_size - 1) // block_size
        page_bytes = block_size * pages.size(-1) * pages.element_size()
        chunk = max(1, _RESTORE_CHUNK_BYTES // page_bytes)
        destinations = [t[slot] for pair in prefix_kv for t in pair]
        widths = [t.size(0) * t.size(-1) for t in destinations]
        for first in range(0, count, chunk):
            last = min(first + chunk, count)
            begin, end = first * block_size, min(last * block_size, length)
            # Gather whole logical pages before flattening, skipping page
            # padding and the unverified tail of the final block.
            rows = pages.index_select(0, table[first:last]).flatten(0, 1)[: end - begin]
            for dest, values in zip(destinations, rows.split(widths, -1), strict=True):
                part = values.view(end - begin, dest.size(0), dest.size(-1))
                dest[:, begin:end].copy_(part.transpose(0, 1))

    def _restore_projected(self, pages, slot, length, execution):
        chunk = execution.projected.size(0)
        for begin in range(0, length, chunk):
            end = min(begin + chunk, length)
            positions, blocks, offsets = self._indices(slot, begin, end)
            hidden = pages[blocks, offsets]
            kv = execution.model.prepare_context_kv(hidden[None], positions[None])
            execution.context.values[slot, begin:end].copy_(hidden)
            for dest, source in zip(execution.prefix_kv, kv, strict=True):
                for cache, value in zip(dest, source, strict=True):
                    cache[slot, :, begin:end].copy_(value[0])

    def restore(self, updates, execution):
        if not self.pending:
            return
        context = execution.context
        pages = self._pages(execution)
        for slot, req_id, start, _, _ in updates:
            if slot not in self.pending:
                continue
            if self.pending[slot] != (req_id, start):
                raise RuntimeError(
                    "LEAGLE PD prefix does not match the first decode position"
                )
            if self.transfer_draft_kv:
                # update_batch appends the nonempty local suffix before rollout.
                # With KV reuse only its final hidden state is ever consumed.
                self._restore_kv(pages, slot, start, execution.prefix_kv)
            else:
                self._restore_projected(pages, slot, start, execution)
            context.request_ids[slot] = req_id
            context.lengths[slot] = start
            del self.pending[slot]
            logger.info_once(
                "LEAGLE PD restored the transferred draft prefix (%s)",
                "direct KV" if self.transfer_draft_kv else "projected features",
                scope="process",
            )
