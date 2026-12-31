# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Incremental target KV and batched eager/FULL LEAGLE execution."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import torch

from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.spec_decode.leagle.graph import capture_buckets


@dataclass(frozen=True)
class LEagleExecutionOptions:
    reuse_context_kv: bool = True
    static_draft_kv: bool = True
    batch_drafts: bool = True
    fused_projections: bool = True
    fused_rmsnorm: bool = True
    fused_add_rmsnorm: bool = False
    fused_swiglu: bool = False
    share_prefix_kv: bool = False
    extra_context_buckets: list[int] | None = None

    @classmethod
    def from_config(cls, config, *, long_npu_context=False):
        values = {
            name: getattr(config, "leagle_" + name, field.default)
            for name, field in cls.__dataclass_fields__.items()
        }
        if values["share_prefix_kv"] is None:
            values["share_prefix_kv"] = long_npu_context
        return cls(**values)

    @property
    def optimized_executor(self):
        return self.reuse_context_kv or self.static_draft_kv or self.batch_drafts


class LEagleExecution:
    def __init__(
        self,
        model,
        context,
        max_tokens,
        tokens,
        options,
        *,
        dtype,
        device,
        paged_backend=None,
    ):
        self.model, self.context, self.options = model, context, options
        self.tokens = tokens
        self.paged_backend = paged_backend
        self.fast_dispatch = False
        self.flat_kv_update = None
        requests, self.capacity, width = context.values.shape
        self.batch_capacity = requests if options.batch_drafts else 1
        self.features = torch.zeros(
            max_tokens, model.fc.in_features, dtype=dtype, device=device
        )
        self.positions = torch.zeros(max_tokens, dtype=torch.long, device=device)
        self.projected = torch.zeros(max_tokens, width, dtype=dtype, device=device)
        self.batch_metadata = torch.ones(
            2, self.batch_capacity, dtype=torch.long, device=device
        )
        self.lengths = self.batch_metadata[1]
        self.anchor = torch.zeros(requests, 1, dtype=torch.long, device=device)
        self.slots = self.batch_metadata[0]
        self.slots.zero_()
        offsets = torch.arange(max_tokens, dtype=torch.long, device="cpu")
        self.update_padding = torch.stack(
            (requests + offsets // self.capacity, offsets % self.capacity, offsets),
            dim=-1,
        )
        self.update_metadata = self.update_padding.to(device=device, copy=True)
        sink_rows = (max_tokens + self.capacity - 1) // self.capacity
        # Private sink rows give every padded batch write a distinct address.
        self.context_storage = torch.cat(
            (context.values, context.values.new_zeros(sink_rows, self.capacity, width)),
            dim=0,
        )
        context.values = self.context_storage[:requests]

        def allocate_kv(batch, capacity):
            return tuple(
                tuple(
                    torch.zeros(
                        batch,
                        layer.self_attn.num_kv_heads,
                        capacity,
                        layer.self_attn.head_dim,
                        dtype=dtype,
                        device=device,
                    )
                    for _ in range(2)
                )
                for layer in model.layers
            )

        if paged_backend is not None:
            model.validate_static_rollout()
            self.new_kv = allocate_kv(1, max_tokens)
            self.feature_buckets = capture_buckets(max_tokens)
            self.update_buckets = capture_buckets(max_tokens)
            self._init_pages(requests, sink_rows)
            return

        # Only an unpadded batch covering the entire slot pool can append
        # scratch KV in place. Inactive slots can have longer live prefixes.
        eligible = (
            bool(options.share_prefix_kv)
            and self.batch_capacity == requests
            and options.reuse_context_kv
            and options.static_draft_kv
        )
        # Window cropping moves the start of a prefix. A single slot can
        # still skip selection, but needs a separate workspace for the crop.
        self.share_prefix_kv = eligible and all(
            layer.self_attn.sliding_window is None for layer in model.layers
        )
        self.direct_prefix = self.share_prefix_kv or (eligible and requests == 1)
        self.physical_slots = None
        self.partial_attention = ()
        self.batch_buckets = capture_buckets(self.batch_capacity)
        rows = requests + sink_rows
        self.kv_stride = (
            self.capacity + tokens if self.share_prefix_kv else self.capacity
        )
        if self.share_prefix_kv and requests > 1:
            # Never round a partial batch up to the in-place graph. This
            # keeps graph selection independent of the runtime slot order.
            if self.batch_buckets[-2] < requests - 1:
                self.batch_buckets = (*self.batch_buckets[:-1], requests - 1, requests)
            self.physical_slots = torch.arange(requests, device=device)
            self.partial_attention = allocate_kv(requests - 1, self.kv_stride)
        self.workspace = (
            model.allocate_static_kv(
                rows if self.share_prefix_kv else self.batch_capacity,
                self.capacity,
                tokens,
                dtype=dtype,
                device=device,
            )
            if options.static_draft_kv
            else None
        )
        if self.share_prefix_kv:
            storage = self.workspace.attention
        else:
            storage = (
                allocate_kv(rows, self.capacity) if options.reuse_context_kv else ()
            )
        self.prefix_storage = tuple(
            tuple(t.transpose(1, 2) for t in pair) for pair in storage
        )
        self.prefix_kv = tuple(
            tuple(t[:requests, :, : self.capacity] for t in pair) for pair in storage
        )
        self.new_kv = allocate_kv(1, max_tokens) if options.reuse_context_kv else ()
        if options.reuse_context_kv:
            model.validate_static_rollout()
        self.context_buckets = capture_buckets(self.capacity, minimum=128)
        if options.extra_context_buckets:
            extra = {n for n in options.extra_context_buckets if 0 < n <= self.capacity}
            self.context_buckets = tuple(sorted(extra.union(self.context_buckets)))
        self.feature_buckets = capture_buckets(max_tokens)
        self.update_buckets = capture_buckets(max_tokens)

    def _init_pages(self, requests, sinks):
        # Fixed private pages per runner slot. Never alias target cache pages.
        page = 128
        blocks = math.ceil((self.capacity + self.tokens) / page)
        self.kv_stride = blocks * page
        self.batch_buckets = capture_buckets(self.batch_capacity)
        self.context_buckets = (self.capacity,)
        self.share_prefix_kv = self.direct_prefix = False
        self.physical_slots = None
        self.workspace = None
        device = self.features.device
        self.page_ids = torch.arange(blocks, device=device, dtype=torch.int32)
        self.offsets = torch.arange(
            self.batch_capacity + 1, device=device, dtype=torch.int32
        )
        self.steps = torch.arange(self.tokens, device=device, dtype=torch.long)
        # Padded rows use distinct short scratch ranges in the update sink.
        # The update and rollout run in order and never read each other's sink.
        pad_blocks = math.ceil((1 + self.tokens) / page)
        sink_tokens = self.projected.size(0) + (sinks - 1) * (
            self.kv_stride - self.capacity
        )
        self.num_pages = requests * blocks + max(
            math.ceil(sink_tokens / page), self.batch_capacity * pad_blocks
        )
        self.pad_pages = requests * blocks + self.offsets[:-1] * pad_blocks

        def allocate(layer):
            a = layer.self_attn
            shape = (self.num_pages, page, a.num_kv_heads, a.head_dim)
            return tuple(self.features.new_zeros(shape) for _ in range(2))

        self.pages = tuple(allocate(layer) for layer in self.model.layers)
        self.prefix_storage = tuple(
            tuple(
                t[: requests * blocks].view(requests, self.kv_stride, *t.shape[2:])
                for t in pair
            )
            for pair in self.pages
        )
        self.prefix_kv = tuple(
            tuple(t[:, : self.capacity].transpose(1, 2) for t in pair)
            for pair in self.prefix_storage
        )
        self._stage_capture_slots()

    def _stage_capture_slots(self):
        # Synthetic runs append beyond the longest possible verified prefix.
        self.slots.copy_(self.offsets[:-1])
        self.lengths.fill_(self.capacity)

    def _paged_rollout(self, slots, lengths):
        batch = slots.size(0)
        blocks = self.page_ids.size(0)
        first = torch.where(lengths > 0, slots.int() * blocks, self.pad_pages[:batch])
        table = (first[:, None] + self.page_ids[None, :]).clamp_max_(self.num_pages - 1)
        lengths = lengths.clamp_min(1)
        state = self.context.values[slots, lengths - 1].unsqueeze(1)
        positions = lengths[:, None] + self.steps[None, :]
        writes = first.long()[:, None] * 128 + positions
        seq = (positions + 1).T.contiguous().int()
        offsets = self.offsets[: batch + 1]

        def step_layers(step):
            meta = self.paged_backend.prepare(seq[step], table, offsets)
            return tuple(
                partial(self._paged_attention, pair, writes, step, meta)
                for pair in self.pages
            )

        return self.model.propose_cached(
            state,
            self.pages,
            lengths,
            self.anchor.index_select(0, slots),
            self.tokens,
            paged=step_layers,
        )

    def _paged_attention(self, pages, writes, step, meta, query, key, value, past):
        # Recurrent layers share the verified prefix but each visit needs its
        # own synthetic history. Restore only that short suffix on each visit.
        present = None
        if self.model._single_attention_visit:
            indices = writes[:, step]
        else:
            if past is not None:
                key = torch.cat((past[0], key), dim=2)
                value = torch.cat((past[1], value), dim=2)
            present = (key, value)
            indices = writes[:, : step + 1]
        indices = indices.reshape(-1).contiguous()
        for dst, src in zip(pages, (key, value)):
            self.paged_backend.write(dst, indices, src.transpose(1, 2).flatten(0, 1))
        out = self.paged_backend.attend(query.squeeze(2).contiguous(), pages, meta)
        return out, present

    def projection_forward(self, size):
        projected = self.model.project_context(self.features[:size])
        kv = (
            self.model.prepare_context_kv(projected[None], self.positions[None, :size])
            if self.options.reuse_context_kv
            else ()
        )
        self.projected[:size].copy_(projected)
        for destination, source in zip(self.new_kv, kv):
            for storage, value in zip(destination, source):
                storage[:, :, :size].copy_(value)
        return self.projected[:size]

    @torch.inference_mode()
    def project(self, features, positions, graphs=None):
        count = features.shape[0]
        if not 0 < count <= self.features.shape[0]:
            raise ValueError("LEAGLE projection exceeds token buffer capacity")
        self.features[:count].copy_(features)
        self.positions[:count].copy_(positions[:count])
        if graphs is not None:
            graphs.project(count)
        else:
            self.projection_forward(count)
        return self.projected[:count]

    def prepare_flat_kv_update(self, scatter):
        """Resolve contiguous, head-major cache views once before capture."""
        self.flat_kv_update = None
        if getattr(self, "paged_backend", None) is not None:
            return False
        if (
            not callable(scatter)
            or not self.prefix_storage
            or len(self.prefix_storage) != len(self.new_kv)
        ):
            return False
        groups: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        tokens = self.projected.size(0)
        # Physical rows include draft scratch space when sharing the prefix.
        capacity = self.kv_stride
        for caches, values in zip(self.prefix_storage, self.new_kv, strict=True):
            if len(caches) != 2 or len(values) != 2:
                return False
            for cache, value in zip(caches, values, strict=True):
                if any(
                    t.ndim != 4
                    or t.layout != torch.strided
                    or t.device != self.projected.device
                    or t.dtype != self.projected.dtype
                    or t.storage_offset() != 0
                    for t in (cache, value)
                ):
                    return False
                physical = cache.transpose(1, 2)
                if not physical.is_contiguous() or not value.is_contiguous():
                    return False
                rows, heads, size, width = physical.shape
                # Include all padding slots, even when a bucket crosses
                # multiple context lengths. Use the rank-local head count.
                if rows != self.context_storage.size(0) or size != capacity:
                    return False
                if min(heads, width) < 1 or value.shape != (1, heads, tokens, width):
                    return False
                groups.setdefault(heads, []).append(
                    (physical.view(-1, width), value.view(-1, width))
                )
        # A TP shard can own a single KV head, either sharded or replicated.
        # Its physical rows need no expansion by per-head offsets.
        single_head_pairs = groups.pop(1, [])
        mappings = []
        for heads, pairs in groups.items():
            head = torch.arange(heads, dtype=torch.long, device=self.features.device)
            mappings.append((heads, head * capacity, head * tokens, pairs))

        def write(slots, positions, source):
            if single_head_pairs:
                dst = (slots * capacity + positions).view(-1, 1)
                src = source.contiguous()
                for target, values in single_head_pairs:
                    scatter(target, dst, values.index_select(0, src))
            for heads, dst_offset, src_offset, pairs in mappings:
                # Each (slot, head) has its own consecutive block of positions.
                base = slots * (heads * capacity) + positions
                dst = (base[:, None] + dst_offset).view(-1, 1)
                src = (source[:, None] + src_offset).flatten()
                for target, values in pairs:
                    scatter(target, dst, values.index_select(0, src))

        self.flat_kv_update = write
        return True

    def update_forward(self, size):
        slots, positions, source = self.update_metadata[:size].unbind(-1)
        self.context_storage.index_put_(
            (slots, positions), self.projected.index_select(0, source)
        )
        if self.paged_backend is not None:
            indices = slots * self.kv_stride + positions
            for pages, values in zip(self.pages, self.new_kv):
                for dst, src in zip(pages, values):
                    selected = src[0].transpose(0, 1).index_select(0, source)
                    self.paged_backend.write(dst, indices, selected)
            return self.update_metadata
        # Select once at capture time. At the full projection size there
        # are no source rows to skip and per-head indexing can cost more.
        if self.flat_kv_update is not None and size < self.projected.size(0):
            self.flat_kv_update(slots, positions, source)
            return self.update_metadata
        for target, values in zip(self.prefix_storage, self.new_kv):
            for storage, value in zip(target, values):
                storage.index_put_(
                    (slots, positions), value[0].transpose(0, 1).index_select(0, source)
                )
        return self.update_metadata

    @torch.inference_mode()
    def update(self, slot, request_id, start, begin, end, graphs=None):
        self.update_batch([(slot, request_id, start, begin, end)], graphs)
        return self.context.values[slot : slot + 1, : self.context.lengths[slot]]

    def stage_updates(self, metadata, size):
        if self.features.device.type == "cpu":
            self.update_metadata[:size].copy_(metadata[:size])
        else:
            from vllm.utils.torch_utils import async_tensor_h2d

            async_tensor_h2d(metadata[:size], out=self.update_metadata[:size])

    def begin_verdicts(self, rejected, sampled, positions):
        """Order the three D2H reads before projection on the current stream."""
        device = self.features.device
        if not self.fast_dispatch or device.type == "cpu":
            return None
        sources = (rejected, sampled, positions)
        if any(
            x.device != device
            or x.ndim != 1
            or x.dtype not in (torch.int32, torch.int64)
            for x in sources
        ):
            return None
        backend = torch.get_device_module(device)
        if backend.current_device() != device.index:
            return None
        # Each copy has a distinct lifetime. A later call cannot overwrite
        # a host buffer that an earlier transfer is still using.
        dest = tuple(
            torch.empty(x.shape, dtype=x.dtype, device="cpu", pin_memory=True)
            for x in sources
        )
        ready = backend.Event()
        for cpu, src in zip(dest, sources):
            cpu.copy_(src, non_blocking=True)
        ready.record()
        return ready, dest

    def _pack_updates(self, updates, total, size):
        # Only the live bucket is transferred. Padded destinations must keep
        # their original, distinct positions in the private sink.
        host = torch.empty(
            (size, 3),
            dtype=torch.long,
            device="cpu",
            pin_memory=self.features.device.type != "cpu",
        )
        dst, template = host.numpy(), self.update_padding.numpy()
        dst[total:] = template[total:size]
        offset = 0
        for slot, _, start, begin, end in updates:
            length = end - begin
            count = template[:length, 2]
            group = dst[offset : offset + length]
            group[:, 0] = slot
            group[:, 1] = start + count
            group[:, 2] = begin + count
            offset += length
        return host

    @torch.inference_mode()
    def update_batch(self, updates, graphs=None):
        """Validate request suffixes, then scatter all valid tokens in one replay."""
        # Fast packing revisits the validated records. Consume iterators once.
        if self.fast_dispatch and not isinstance(updates, (tuple, list)):
            updates = list(updates)
        if not updates:
            return
        if graphs is not None:
            graphs._ready()
        metadata = None if self.fast_dispatch else self.update_padding.clone()
        ids, lengths = self.context.request_ids.copy(), self.context.lengths.copy()
        seen, total = set(), 0
        try:
            for slot, request_id, start, begin, end in updates:
                if not 0 <= slot < self.context.values.shape[0] or slot in seen:
                    raise ValueError("LEAGLE cache batch requires distinct valid slots")
                seen.add(slot)
                if not 0 <= begin < end <= self.projected.shape[0]:
                    raise ValueError(
                        "LEAGLE cache update exceeds projected token buffer"
                    )
                length = end - begin
                if total + length > self.projected.shape[0]:
                    raise ValueError(
                        "LEAGLE cache batch exceeds projected token buffer"
                    )
                self.context.advance(slot, request_id, start, length)
                if metadata is not None:
                    offsets = torch.arange(length, dtype=torch.long, device="cpu")
                    metadata[total : total + length, 0] = slot
                    metadata[total : total + length, 1] = start + offsets
                    metadata[total : total + length, 2] = begin + offsets
                total += length
            size = LEagleOptimizedGraphRunner.bucket(self.update_buckets, total)
            if metadata is None:
                metadata = self._pack_updates(updates, total, size)
            self.stage_updates(metadata, size)
        except Exception:
            # Do not leave earlier requests advanced if a later suffix is invalid.
            self.context.request_ids[:] = ids
            self.context.lengths[:] = lengths
            raise
        if graphs is not None:
            graphs.update(total)
        else:
            self.update_forward(total)

    def _gather_partial_attention(self, slots, capacity):
        # Pack each bucket at the start of a separate buffer. Using a slice
        # of the maximum-length layout would give index_select a strided out.
        # Include the scratch tail, which is overwritten before attention.
        width = capacity + self.tokens

        def gather(source, buffer):
            shape = (slots.size(0), source.size(1), width, source.size(3))
            out = buffer.view(-1)[: math.prod(shape)].view(shape)
            return torch.index_select(
                source[: self.batch_capacity, :, :width], 0, slots, out=out
            )

        return tuple(
            tuple(gather(t, dst) for t, dst in zip(pair, buffers))
            for pair, buffers in zip(self.workspace.attention, self.partial_attention)
        )

    def rollout_forward(self, batch, capacity):
        lengths = self.lengths[:batch]
        slots = self.slots[:batch]
        if self.paged_backend is not None:
            return self._paged_rollout(slots, lengths)
        direct = self.direct_prefix and batch == self.batch_capacity
        # Full batches use physical order for all large tensors. Only the
        # small draft token output needs to return to scheduler order.
        reorder = direct and self.physical_slots is not None
        rows = self.physical_slots if reorder else slots
        state = self.context.values[rows, lengths - 1].unsqueeze(1)
        workspace = (
            self.workspace.view(batch, capacity, self.tokens)
            if self.workspace is not None
            else None
        )
        if direct:
            kv = tuple(
                tuple(t[:, :, :capacity] for t in pair) for pair in self.prefix_kv
            )
        elif self.share_prefix_kv:
            workspace.attention = self._gather_partial_attention(slots, capacity)
            kv = tuple(
                tuple(t[:, :, :capacity] for t in pair) for pair in workspace.attention
            )
        elif self.options.reuse_context_kv:
            kv = tuple(
                tuple(t[:, :, :capacity].index_select(0, slots) for t in pair)
                for pair in self.prefix_kv
            )
        else:
            context = self.context.values[:, :capacity].index_select(0, slots)
            positions = torch.arange(capacity, device=context.device)[None].expand(
                batch, -1
            )
            kv = self.model.prepare_context_kv(context, positions)
        proposals = self.model.propose_cached(
            state,
            kv,
            lengths,
            self.anchor if direct else self.anchor.index_select(0, slots),
            self.tokens,
            workspace,
            prefix_in_workspace=self.share_prefix_kv,
        )
        return proposals.index_select(0, slots) if reorder else proposals

    @contextmanager
    def preserve_capture_prefix(self, batch, capacity):
        # During replay the valid prefix ends at or before the bucket boundary.
        # Recapture can visit a smaller bucket with a longer live request.
        saved = []
        if (
            self.share_prefix_kv
            and batch == self.batch_capacity
            and capacity < self.capacity
        ):
            for pair in self.prefix_kv:
                for t in pair:
                    tail = t[:, :, capacity : capacity + self.tokens]
                    saved.append((tail, tail.clone()))
        try:
            yield
        finally:
            for tail, original in saved:
                tail.copy_(original)

    @torch.inference_mode()
    def stage(self, slots, batch):
        device = self.slots.device
        pad_length = 0 if self.paged_backend is not None else 1
        # update_batch validates that all active slots are distinct.
        lengths = (
            self.context.lengths
            if self.physical_slots is not None and batch == self.batch_capacity
            else [self.context.lengths[slot] for slot in slots]
        )
        if self.fast_dispatch:
            # Use a contiguous destination even when batch < batch_capacity.
            # Pin fresh sources so that no replay waits for a blocking H2D.
            meta = torch.empty(
                self.batch_metadata.shape,
                dtype=torch.long,
                device="cpu",
                pin_memory=device.type != "cpu",
            )
            array = meta.numpy()
            n = len(slots)
            array[0, :n] = slots
            array[1, :n] = lengths
            array[0, n:] = 0
            array[1, n:] = pad_length
            self.batch_metadata.copy_(meta, non_blocking=True)
            return
        padded_slots = slots + [0] * (batch - len(slots))
        lengths = lengths + [pad_length] * (batch - len(slots))
        self.batch_metadata[:, :batch].copy_(
            torch.tensor([padded_slots, lengths], device=device)
        )

    @torch.inference_mode()
    def propose(self, active, anchors, result, count, graphs=None):
        if not active or count == 0:
            return result
        if not 0 < count <= self.tokens:
            raise ValueError("LEAGLE proposal exceeds configured draft length")
        self.anchor.copy_(anchors[: self.anchor.shape[0], :1])
        size = self.batch_capacity
        for begin in range(0, len(active), size):
            group = active[begin : begin + size]
            slots = [slot for _, slot in group]
            batch = LEagleOptimizedGraphRunner.bucket(self.batch_buckets, len(slots))
            length = max(self.context.lengths[slot] for slot in slots)
            capacity = self.rollout_capacity(length, graphs is not None)
            self.stage(slots, batch)
            tokens = (
                graphs.rollout(batch, capacity)
                if graphs is not None
                else self.rollout_forward(batch, capacity)
            )
            first = group[0][0]
            if self.fast_dispatch and all(
                row == first + i for i, (row, _) in enumerate(group)
            ):
                result[first : first + len(group), :count].copy_(
                    tokens[: len(group), :count]
                )
                continue
            for index, (row, _) in enumerate(group):
                result[row, :count].copy_(tokens[index, :count])
        return result

    def rollout_capacity(self, length, replay):
        # Eager can use a smaller shape. Bound shape churn while avoiding a
        # near doubling of the attention span just above a power of two.
        bucket = LEagleOptimizedGraphRunner.bucket(self.context_buckets, length)
        if (
            not replay
            and self.options.reuse_context_kv
            and self.options.share_prefix_kv
            and length > 4096
        ):
            return min(bucket, ((length + 127) // 128) * 128)
        return bucket

    @torch.inference_mode()
    def profile(self):
        if self.paged_backend is not None:
            self._stage_capture_slots()
            self.stage_updates(self.update_padding, self.update_padding.shape[0])
        self.projection_forward(self.features.shape[0])
        self.update_forward(self.update_buckets[-1])
        self.rollout_forward(self.batch_capacity, self.capacity)


class LEagleOptimizedGraphRunner(CudaGraphManager):
    """Framework lifecycle marker releases profiling graphs, retaining inputs."""

    def __init__(self, execution, backend):
        self.execution, self.backend = execution, backend
        self.projections, self.rollouts = {}, {}
        self.updates = {}
        self.projection_replays = self.proposal_replays = 0
        self.update_replays = 0

    @staticmethod
    def bucket(sizes, count):
        if count < 1 or count > sizes[-1]:
            raise ValueError("LEAGLE input exceeds captured buffer capacity")
        return next(size for size in sizes if size >= count)

    def needs_capture(self):
        state = self.execution
        return (
            len(self.updates) != len(state.update_buckets)
            or len(self.projections) != len(state.feature_buckets)
            or len(self.rollouts)
            != (len(state.batch_buckets) * len(state.context_buckets))
        )

    @torch.inference_mode()
    def capture(self):
        if not self.needs_capture():
            return
        state = self.execution
        if state.paged_backend is not None:
            state._stage_capture_slots()
        for size in reversed(state.feature_buckets):
            self.projections[size] = self.backend.capture(
                lambda size=size: state.projection_forward(size)
            )
        # Warmup/capture writes only the private sink, never live request rows.
        state.stage_updates(state.update_padding, state.update_padding.shape[0])
        for size in reversed(state.update_buckets):
            self.updates[size] = self.backend.capture(
                lambda size=size: state.update_forward(size)
            )
        for batch in reversed(state.batch_buckets):
            for capacity in reversed(state.context_buckets):
                state.lengths[:batch].fill_(capacity)
                with state.preserve_capture_prefix(batch, capacity):
                    self.rollouts[batch, capacity] = self.backend.capture(
                        lambda batch=batch, capacity=capacity: state.rollout_forward(
                            batch, capacity
                        )
                    )

    def _ready(self):
        if self.needs_capture():
            raise RuntimeError("Optimized LEAGLE graphs were not captured")

    def project(self, count):
        self._ready()
        size = self.bucket(self.execution.feature_buckets, count)
        graph, output = self.projections[size]
        graph.replay()
        self.projection_replays += 1
        return output

    def rollout(self, batch, capacity):
        self._ready()
        graph, output = self.rollouts[batch, capacity]
        graph.replay()
        self.proposal_replays += 1
        return output

    def update(self, count):
        self._ready()
        size = self.bucket(self.execution.update_buckets, count)
        graph, _ = self.updates[size]
        graph.replay()
        self.update_replays += 1
