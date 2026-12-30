# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transfer LEAGLE's projected target prefix with the target's paged KV."""

import hashlib

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


class LEaglePDContext:
    """A cache-only layer. The target and draft attention never attend to it."""

    @classmethod
    def register(cls, config, model):
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.models.extract_hidden_states import (
            CacheOnlyAttentionLayer,
        )

        # Mooncake matches layers by name. Refuse incompatible projections even
        # when two drafts have the same hidden size. Hash once at model load,
        # before capture. Both fc and hidden_norm are replicated across TP.
        signature = hashlib.sha256()
        signature.update(str(tuple(model.target_layer_ids)).encode())
        signature.update(str(model.hidden_norm.variance_epsilon).encode())
        for weight in (model.fc.weight, model.hidden_norm.weight):
            signature.update(
                weight.detach().cpu().contiguous().view(torch.uint8).numpy()
            )
        index = config.model_config.hf_text_config.num_hidden_layers
        tp = config.parallel_config.tensor_parallel_size
        name = f"leagle.layers.{index}.context_tp{tp}_{signature.hexdigest()}"
        with set_current_vllm_config(config):
            layer = CacheOnlyAttentionLayer(
                num_heads=1, head_size=model.fc.out_features, prefix=name
            )
        layer.is_draft_layer = True
        return cls(layer, is_producer=config.kv_transfer_config.is_kv_producer)

    def __init__(self, layer, *, is_producer: bool):
        self.layer = layer
        self.is_producer = is_producer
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

    def _indices(self, slot, start, end):
        if end > self.tables.num_blocks.np[self.group, slot] * self.block_size:
            raise RuntimeError("LEAGLE PD prefix exceeds allocated blocks")
        table = self.tables.block_tables[self.group].gpu[slot]
        positions = torch.arange(start, end, device=table.device)
        blocks = table.index_select(0, positions // self.block_size).long()
        return positions, blocks, positions % self.block_size

    def _pages(self, reference):
        cache = self.layer.kv_cache
        if (
            cache.shape[1:] != (1, self.block_size, reference.size(-1))
            or cache.dtype != reference.dtype
            or cache.device != reference.device
        ):
            raise RuntimeError("Incompatible LEAGLE PD hidden-state cache layout")
        # The outer page stride may include padding. Never flatten across pages.
        return cache[:, 0]

    def publish(self, updates, projected):
        if not updates or getattr(self.tables, "redirect_writes_to_null_block", False):
            return
        pages = self._pages(projected)
        for slot, _, start, begin, end in updates:
            _, blocks, offsets = self._indices(slot, start, start + end - begin)
            pages[blocks, offsets] = projected[begin:end]

    def restore(self, updates, execution):
        if not self.pending:
            return
        context = execution.context
        pages = self._pages(context.values)
        chunk = execution.projected.size(0)
        for slot, req_id, start, _, _ in updates:
            if slot not in self.pending:
                continue
            if self.pending[slot] != (req_id, start):
                raise RuntimeError(
                    "LEAGLE PD prefix does not match the first decode position"
                )
            # Rebuild each TP rank's local K/V with absolute RoPE positions.
            # Keep the current step's projected/new_kv graph outputs intact.
            for begin in range(0, start, chunk):
                end = min(begin + chunk, start)
                positions, blocks, offsets = self._indices(slot, begin, end)
                hidden = pages[blocks, offsets]
                kv = execution.model.prepare_context_kv(hidden[None], positions[None])
                context.values[slot, begin:end].copy_(hidden)
                for dest, source in zip(execution.prefix_kv, kv, strict=True):
                    for cache, value in zip(dest, source, strict=True):
                        cache[slot, :, begin:end].copy_(value[0])
            context.request_ids[slot] = req_id
            context.lengths[slot] = start
            del self.pending[slot]
            logger.info_once(
                "LEAGLE PD restored the transferred draft prefix", scope="process"
            )
