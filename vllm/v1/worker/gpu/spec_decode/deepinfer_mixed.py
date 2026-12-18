# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online pricing for vLLM batches that interleave prompt chunks and DSpark.

This is an extension to DeepInfer's decode-only estimator. Its observations
never update the pure decode curve. Only the TP leader collects device times.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from statistics import median

import numpy as np

from vllm.v1.worker.gpu.async_utils import StepTimingEvents
from vllm.v1.worker.gpu.spec_decode.mixed_budget_increments import (
    MixedBudgetIncrements,
    MixedTiming,
)

_MIN_HISTORY = 5
_HISTORY = 128
_RECENT = 17
_MAX_PENDING = 8


@dataclass(frozen=True, slots=True)
class MixedLoad:
    requests: int
    prompt_tokens: int
    context: int
    prefill_work: int = 0
    decode_requests: int = 0


@dataclass(frozen=True, slots=True)
class _Prediction:
    load: MixedLoad
    tokens: int
    budget: int
    padded: int
    mode: str
    prior_ms: float
    predicted_ms: float
    online: bool


class MixedBatchCosts:
    """Estimate F0(padded) + forward residual + sampler/drafter latency.

    F0 uses the raw warm-up measurements. Map each proposed total to the
    *mixed* dispatch shape, which can differ from the FULL decode graph.
    Use actual step residuals, not a common throughput multiplier, so the
    cost of admitting more drafts is evaluated relative to the current load.
    """

    def __init__(self, *, marginal: bool = False):
        self._increments = defaultdict(MixedBudgetIncrements) if marginal else None
        self._timings = defaultdict(lambda: deque(maxlen=_HISTORY))
        self._calibrated = None
        self.counters: Counter[str] = Counter()
        self._history: dict[str, deque] = defaultdict(lambda: deque(maxlen=_HISTORY))
        self._pending: deque[tuple[StepTimingEvents, _Prediction]] = deque()
        self._next: _Prediction | None = None
        self._active: _Prediction | None = None
        self._modes: list[str] = []
        self._padded = np.empty(0, dtype=np.intp)

    def configure(
        self, limit, capture_limit, dispatch, forward_curve, draft_curve,
        *, static_costs=None,
    ):
        """Resolve the non-uniform dispatch map on the host once after capture."""
        self._static_costs = static_costs
        self._padded = np.arange(limit + 1, dtype=np.intp)
        self._modes = ["NONE"] * (limit + 1)
        for tokens in range(1, min(limit, capture_limit) + 1):
            desc = dispatch(1, tokens, None, 0, max_query_len=None)
            self._modes[tokens] = desc.cg_mode.name
            self._padded[tokens] = desc.num_tokens
        self._forward = np.interp(
            self._padded, *np.asarray(forward_curve, dtype=np.float64).T
        )
        self._forward = np.maximum.accumulate(self._forward)
        self._draft_curve = np.asarray(draft_curve, dtype=np.float64).T

    def _estimate(self, mode: str, load: MixedLoad) -> tuple[float, float, bool]:
        items = self._history[mode]
        if len(items) < _MIN_HISTORY:
            return 0.0, float(np.interp(load.requests, *self._draft_curve)), False
        # Back off to recent observations of this mode only when sparse.
        # Compare scheduled prompt chunks, not original prompt lengths.
        near = []
        for other, residual, sample in reversed(items):
            if (
                abs(other.requests - load.requests) <= max(4, load.requests // 4)
                and abs(other.prompt_tokens - load.prompt_tokens)
                <= max(32, load.prompt_tokens // 2)
                and abs(other.context - load.context) <= max(256, load.context // 2)
            ):
                near.append((other, residual, sample))
                if len(near) >= _RECENT:
                    break
        history = near if len(near) >= _MIN_HISTORY else list(items)[-_RECENT:]
        return median(v[1] for v in history), median(v[2] for v in history), True

    def prices(self, load: MixedLoad, base: int, max_budget: int) -> np.ndarray:
        """Return one price for every valid verification budget, including zero."""
        self.retire()
        self._next = None
        last = base + max_budget
        if self._increments is not None:
            return self._marginal_prices(load, base, last)
        prices = self._forward[base : last + 1].copy()
        first = base
        while first <= last:
            mode = self._modes[first]
            # Usually just PIECEWISE, occasionally followed by the eager tail.
            end = first + 1
            while end <= last and self._modes[end] == mode:
                end += 1
            extra, sampler, _ = self._estimate(mode, load)
            part = prices[first - base : end - base]
            np.maximum(part + extra, 0.01, out=part)
            part += sampler
            first = end
        # Do not reward crossing into an unobserved execution mode.
        return np.maximum.accumulate(prices)

    def _marginal_prices(self, load: MixedLoad, base: int, last: int) -> np.ndarray:
        draft, verify = self._static_costs
        static = draft[load.requests] + verify[base:last + 1]
        prices = static.copy()
        self._calibrated = np.zeros(len(prices), dtype=bool)
        first = base
        while first <= last:
            mode = self._modes[first]
            end = first + 1
            while end <= last and self._modes[end] == mode:
                end += 1
            cost_slice = slice(first - base, end - base)
            marginal = self._increments[mode].price(
                load, self._padded[first:end], np.arange(first - base, end - base),
                static[cost_slice], self._timings[mode],
            )
            if marginal is not None:
                prices[cost_slice] = marginal
                self._calibrated[cost_slice] = True
            if first > base:
                k = first - base
                # Preserve the measured startup cost jump across execution modes.
                minimum = prices[k - 1] + max(0.0, static[k] - static[k - 1])
                prices[cost_slice] += max(0.0, minimum - prices[k])
            first = end
        return np.maximum.accumulate(prices)

    def select(self, load: MixedLoad, base: int, budget: int, price: float) -> None:
        tokens = base + budget
        mode = self._modes[tokens]
        online = (
            bool(self._calibrated[budget])
            if self._increments is not None
            else len(self._history[mode]) >= _MIN_HISTORY
        )
        self._next = _Prediction(
            load, tokens, budget, int(self._padded[tokens]), mode,
            float(self._forward[tokens]), float(price), online,
        )
        self.counters["decisions"] += 1
        self.counters["online" if online else "warmup"] += 1
        self.counters["selected_drafts"] += budget

    def begin(self, batch, mode: str) -> bool:
        prediction, self._next = self._next, None
        self._active = None
        if prediction is None:
            return False
        if (
            prediction.load.requests != batch.num_reqs
            or prediction.tokens != batch.num_tokens
            or prediction.padded != batch.num_tokens_after_padding
            or prediction.mode != mode
            or not batch.is_prefilling_np.any()
            or batch.is_prefilling_np.all()
        ):
            self.counters["mismatch"] += 1
            return False
        if len(self._pending) >= _MAX_PENDING:
            self.counters["queue_full"] += 1
            return False
        self._active = prediction
        return True

    def finish(self, events: StepTimingEvents) -> bool:
        if self._active is None:
            return False
        self._pending.append((events, self._active))
        self._active = None
        return True

    def retire(self) -> None:
        while self._pending and self._pending[0][0].drafter_end.query():
            e, prediction = self._pending.popleft()
            f = e.forward_start.elapsed_time(e.forward_end)
            s = e.drafter_start.elapsed_time(e.drafter_end)
            if not (np.isfinite(f) and np.isfinite(s) and f > 0 and s > 0):
                self.counters["invalid"] += 1
                continue
            self._history[prediction.mode].append(
                (prediction.load, f - prediction.prior_ms, s)
            )
            if self._increments is not None:
                timing = MixedTiming(
                    prediction.load, prediction.padded, prediction.budget, f, s,
                )
                estimator = self._increments[prediction.mode]
                pairs_before = len(estimator.pairs)
                estimator.observe(timing)
                self._timings[prediction.mode].append(timing)
                if len(estimator.pairs) > pairs_before:
                    self.counters["pair_window_fills"] += 1
            self.counters["observations"] += 1
            self.counters[prediction.mode] += 1
            if prediction.online:
                prior = float(np.interp(prediction.load.requests, *self._draft_curve))
                self.counters["scored"] += 1
                self.counters["absolute_error_us"] += round(
                    1000 * abs(f + s - prediction.predicted_ms)
                )
                self.counters["prior_error_us"] += round(
                    1000 * abs(f + s - prediction.prior_ms - prior)
                )
