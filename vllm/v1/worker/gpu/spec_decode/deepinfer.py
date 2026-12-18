# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark costs for the single-DP DeepInfer verification policy."""

from bisect import bisect_left, insort
from collections import defaultdict, deque
import math
from statistics import median

import numpy as np

from vllm.v1.worker.gpu.async_utils import StepTimingEvents
from vllm.v1.worker.gpu.spec_decode.deepinfer_mixed import MixedBatchCosts

# DeepInfer csrc/engine/mtp_varlen.hpp at 68f0edbe7f273b2465303b014a5b763b0d3643df.
_FORWARD_WINDOW = 5000
_FORWARD_MIN_SAMPLES = 10
# Require several complete observations at both ends before interpolating.
_LOCAL_MIN_SAMPLES = 8
_SAMPLER_WINDOW = 9
_SAMPLER_MIN_SAMPLES = 5
_MAX_PENDING_STEPS = 8


def _median_of_sorted(values: list[float]) -> float:
    count = len(values)
    middle = count // 2
    if count % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) * 0.5


# Only consecutive, comparable FULL decode steps may form a pair. Keep
# directions separate: a sequence getting longer can bias a one-way sample.
_PAIR_MAX_AGE = 512
_PAIR_WINDOW = 16
_PAIR_MIN_EACH = 2
_PAIR_PRIOR = 4


class GraphDeltaEstimator:
    """Correct differences between adjacent graph prices, not their level."""

    def __init__(self) -> None:
        self.previous: tuple[int, int, int, float] | None = None
        self.pairs: dict[tuple[int, int], tuple[deque, deque]] = {}
        self.step = 0

    def observe(
        self, sizes: list[int], step: int, graph: int, requests: int, total_ms: float,
    ) -> None:
        if not math.isfinite(total_ms) or total_ms <= 0:
            self.previous = None
            return
        prev = self.previous
        self.previous = (step, graph, requests, total_ms)
        if prev is None or prev[0] != step - 1 or graph == prev[1]:
            return
        _, old_graph, old_bs, old_ms = prev
        # At small batch sizes require the same number of requests.
        if abs(requests - old_bs) > min(2, min(requests, old_bs) // 32):
            return
        lo, hi = sorted((graph, old_graph))
        i = bisect_left(sizes, hi)
        if not i or i == len(sizes) or sizes[i] != hi or sizes[i - 1] != lo:
            return
        key = (lo, hi)
        if key not in self.pairs:
            self.pairs[key] = (deque(maxlen=_PAIR_WINDOW), deque(maxlen=_PAIR_WINDOW))
        up, down = self.pairs[key]
        if graph > old_graph:
            up.append((step, total_ms - old_ms))
        else:
            down.append((step, old_ms - total_ms))

    def adjust(
        self,
        actual: np.ndarray,
        prices: np.ndarray,
        counts: dict[int, list[float]],
    ) -> np.ndarray:
        if not self.pairs or actual[0] == actual[-1]:
            return prices
        shift = None
        cutoff = self.step - _PAIR_MAX_AGE
        for (lo, hi), (up, down) in self.pairs.items():
            if lo < actual[0] or hi > actual[-1]:
                continue
            for history in (up, down):
                while history and history[0][0] <= cutoff:
                    history.popleft()
            n = min(len(up), len(down))
            if n < _PAIR_MIN_EACH:
                continue
            j = bisect_left(actual, hi)
            if j == 0 or j == len(actual) or actual[j] != hi or actual[j - 1] != lo:
                continue
            observed = (median(x[1] for x in up) + median(x[1] for x in down)) / 2
            prior = prices[j] - prices[j - 1]
            # Shrink towards the original slope when there are few transitions.
            weight = 2 * n / (2 * n + _PAIR_PRIOR)
            if shift is None:
                shift = np.zeros_like(prices)
            shift[j] = weight * (observed - prior)
        if shift is None:
            return prices
        # Integrate only measured increments. All occurrences of a capped
        # graph have identical prices. The best supported graph stays fixed.
        anchor = max(range(len(actual)), key=lambda i: len(counts.get(actual[i], ())))
        np.cumsum(shift, out=shift)
        adjusted = prices + (shift - shift[anchor])
        return adjusted if np.all(np.isfinite(adjusted) & (adjusted > 0)) else prices


class DeepInferVerificationCosts:
    """Price captured graphs using completed forward and sampler timings."""

    def __init__(
        self, *, local_graph_costs: bool = False, graph_delta_costs: bool = False,
        mixed_online_costs: bool = False,
        mixed_marginal_costs: bool = False,
    ) -> None:
        if local_graph_costs and graph_delta_costs:
            raise ValueError("Choose one DeepInfer graph cost correction.")
        self.deltas = GraphDeltaEstimator() if graph_delta_costs else None
        self.mixed = (
            MixedBatchCosts(marginal=mixed_marginal_costs)
            if mixed_online_costs else None
        )
        self.local_graph_costs = local_graph_costs
        self.graph_sizes: list[int] = []
        self.target_ms: np.ndarray | None = None
        self._pending = deque()
        self._forwards = deque()
        self._by_graph = defaultdict(list)
        self._graph_medians: list[float] = []
        self._by_batch = defaultdict(lambda: deque(maxlen=_SAMPLER_WINDOW))
        self._samplers = deque(maxlen=_SAMPLER_WINDOW)
        self._current = None

    def begin_forward(self, batch, full_graph: bool, *, mode: str = "") -> None:
        self._current = None
        self._retire()
        if self.deltas is not None:
            self.deltas.step += 1
        graph_size = batch.num_tokens_after_padding
        if self.mixed is not None and self.mixed.begin(batch, mode):
            events = StepTimingEvents()
            self._current = (events, graph_size, batch.num_reqs, 0)
            events.forward_start.record()
            return
        if (
            not full_graph or graph_size not in self.graph_sizes
            or len(self._pending) >= _MAX_PENDING_STEPS
            or not batch.num_reqs or batch.is_prefilling_np.any()
        ):
            return
        events = StepTimingEvents()
        step = self.deltas.step if self.deltas is not None else 0
        self._current = (events, graph_size, batch.num_reqs, step)
        events.forward_start.record()

    def end_forward(self) -> None:
        if self._current is not None:
            self._current[0].forward_end.record()

    def begin_sample(self) -> None:
        if self._current is not None:
            self._current[0].drafter_start.record()

    def end_sample(self) -> None:
        if self._current is not None:
            self._current[0].drafter_end.record()
            if self.mixed is None or not self.mixed.finish(self._current[0]):
                self._pending.append(self._current)
            self._current = None

    def _retire(self) -> None:
        if self.mixed is not None:
            self.mixed.retire()
        while self._pending and self._pending[0][0].drafter_end.query():
            events, graph_size, requests, step = self._pending.popleft()
            self.observe(
                graph_size, requests,
                events.forward_start.elapsed_time(events.forward_end),
                events.drafter_start.elapsed_time(events.drafter_end),
                step=step,
            )

    def _update_graph(self, graph: int, residual: float, *, insert: bool) -> None:
        samples = self._by_graph[graph]
        if len(samples) >= _FORWARD_MIN_SAMPLES:
            self._graph_medians.pop(bisect_left(self._graph_medians, _median_of_sorted(samples)))
        if insert:
            insort(samples, residual)
        else:
            samples.pop(bisect_left(samples, residual))
        if len(samples) >= _FORWARD_MIN_SAMPLES:
            insort(self._graph_medians, _median_of_sorted(samples))
        elif not samples:
            del self._by_graph[graph]

    def observe(
        self, graph_size: int, requests: int, forward_ms: float, sampler_ms: float,
        *, step: int | None = None,
    ) -> None:
        assert self.target_ms is not None
        if not (math.isfinite(forward_ms) and math.isfinite(sampler_ms)):
            return
        if self.deltas is not None:
            if step is None:  # Offline timing replay.
                self.deltas.step += 1
                step = self.deltas.step
            self.deltas.observe(
                self.graph_sizes, step, graph_size, requests, forward_ms + sampler_ms,
            )
        residual = (forward_ms - float(self.target_ms[graph_size])) / graph_size
        if len(self._forwards) == _FORWARD_WINDOW:
            old_graph, old_residual = self._forwards.popleft()
            self._update_graph(old_graph, old_residual, insert=False)
        self._forwards.append((graph_size, residual))
        self._update_graph(graph_size, residual, insert=True)
        self._by_batch[requests].append(sampler_ms)
        self._samplers.append(sampler_ms)

    def _graph_correction(
        self, actual: np.ndarray, base_tokens: int, slope: float
    ) -> np.ndarray:
        """Interpolate observed forward residuals in ms, only within support."""
        fallback = slope * actual
        anchors = sorted(
            (g, g * _median_of_sorted(samples))
            for g, samples in self._by_graph.items()
            if g >= base_tokens and len(samples) >= _LOCAL_MIN_SAMPLES
        )
        if len(anchors) < 2:
            return fallback
        sizes, residuals = zip(*anchors)
        local = np.interp(actual, sizes, residuals, left=np.nan, right=np.nan)
        # A noisy baseline at a neighboring graph can give an invalid estimate.
        assert self.target_ms is not None
        usable = np.isfinite(local) & (self.target_ms[actual] + local > 0)
        return np.where(usable, local, fallback)

    def costs(
        self, base_tokens: int, draft_budget: int, requests: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return admissible graph candidates in source order, with local caps."""
        assert self.target_ms is not None
        self._retire()
        graph_sizes = np.asarray(self.graph_sizes, dtype=np.intp)
        graph_sizes = graph_sizes[graph_sizes >= base_tokens]
        if not graph_sizes.size:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)
        admitted = np.minimum(graph_sizes, base_tokens + draft_budget)
        actual = graph_sizes[np.searchsorted(graph_sizes, admitted)]
        local_samples = self._by_batch.get(max(1, requests), ())
        samples = local_samples if len(local_samples) >= _SAMPLER_MIN_SAMPLES else self._samplers
        sampler_ms = median(samples) if len(samples) >= _SAMPLER_MIN_SAMPLES else 0.0
        slope = max(0.0, _median_of_sorted(self._graph_medians)) if self._graph_medians else 0.0
        if self.local_graph_costs and admitted[0] != admitted[-1]:
            correction = self._graph_correction(actual, base_tokens, slope)
        else:
            correction = slope * actual
        prices = self.target_ms[actual] + correction + sampler_ms
        if self.deltas is not None:
            prices = self.deltas.adjust(actual, prices, self._by_graph)
        return admitted - base_tokens, prices


class DeepInferConfidenceHistory:
    """Keep N-2 proposal confidences per request, even across scheduling gaps."""

    def __init__(self, capacity: int, depth: int, copy_slots: int) -> None:
        self._epoch = np.zeros(capacity, dtype=np.int64)
        self._proposed = np.zeros(capacity, dtype=np.int64)
        self._ready = np.zeros((2, capacity), dtype=np.int64)
        self._rates = np.ones((2, capacity, depth), dtype=np.float32)
        self._inflight = [None] * copy_slots

    def reset(self, index: int) -> None:
        self._epoch[index] += 1
        self._proposed[index] = 0
        self._ready[:, index] = 0
        self._rates[:, index] = 1.0

    def submitted(
        self, copy_slot: int, indices: np.ndarray, proposal_width: int | None = None
    ) -> None:
        self._proposed[indices] += 1
        self._inflight[copy_slot] = (
            indices.copy(), self._epoch[indices], self._proposed[indices], proposal_width,
        )

    def completed(self, copy_slot: int, probabilities: np.ndarray) -> None:
        snapshot = self._inflight[copy_slot]
        self._inflight[copy_slot] = None
        if snapshot is None:
            return
        indices, epochs, rounds, proposal_width = snapshot
        live = (self._epoch[indices] == epochs) & (rounds > self._ready[0, indices])
        indices, rounds = indices[live], rounds[live]
        self._rates[1, indices] = self._rates[0, indices]
        self._ready[1, indices] = self._ready[0, indices]
        # A shorter proposal observes only its prefix. Retain the last
        # request-local estimates for positions that were not computed.
        prefix = slice(proposal_width)
        self._rates[0, indices, prefix] = probabilities[indices, prefix]
        self._ready[0, indices] = rounds

    def previous_for_budget(self, indices: np.ndarray) -> np.ndarray:
        wanted = self._proposed[indices] - 1
        ready = self._ready[:, indices]
        row = np.where(ready[0] == wanted, 0, 1)
        available = (wanted > 0) & (ready[row, np.arange(len(indices))] == wanted)
        return np.where(available[:, None], self._rates[row, indices], 1.0)
