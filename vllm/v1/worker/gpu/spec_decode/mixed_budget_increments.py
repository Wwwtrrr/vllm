# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Estimate the latency of changing verification budgets in mixed batches."""

from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.deepinfer_mixed import MixedLoad

_PAIR_LOOKBACK = 6
_PAIR_WINDOW = 96
_MIN_BUDGET_SPAN = 16
_MIN_PER_DIRECTION = 4


@dataclass(frozen=True, slots=True)
class MixedTiming:
    load: "MixedLoad"
    padded: int
    budget: int
    forward_ms: float
    sampling_ms: float


@dataclass(frozen=True, slots=True)
class TimingPair:
    low: MixedTiming
    high: MixedTiming
    went_up: bool


def similar_load(a: "MixedLoad", b: "MixedLoad") -> bool:
    return (
        abs(a.requests - b.requests) <= 3
        and abs(a.prompt_tokens - b.prompt_tokens) <= 24
        and abs(a.context - b.context) <= max(64, b.context // 8)
        and abs(a.prefill_work - b.prefill_work) <= max(1024, b.prefill_work // 6)
        and abs(a.decode_requests - b.decode_requests) <= 3
    )


def directional_median(pairs, attr):
    up, down = [], []
    for pair in pairs:
        slope = attr(pair)
        if slope is not None:
            (up if pair.went_up else down).append(slope)
    if min(len(up), len(down)) < _MIN_PER_DIRECTION:
        return None
    return max(0.0, (median(up) + median(down)) * 0.5)


class MixedBudgetIncrements:
    def __init__(self):
        self.recent: deque[MixedTiming] = deque(maxlen=_PAIR_LOOKBACK)
        self.pairs: deque[TimingPair] = deque(maxlen=_PAIR_WINDOW)
        self._fit = None
        self._dirty = False

    def observe(self, timing: MixedTiming) -> None:
        for prev in reversed(self.recent):
            if (
                abs(prev.budget - timing.budget) < _MIN_BUDGET_SPAN
                or not similar_load(prev.load, timing.load)
            ):
                continue
            up = timing.budget > prev.budget
            lo, hi = (prev, timing) if up else (timing, prev)
            self.pairs.append(TimingPair(lo, hi, up))
            self._dirty = True
            break
        self.recent.append(timing)

    def _fit_pairs(self):
        if not self._dirty:
            return self._fit
        self._dirty = False
        same_graph = directional_median(
            self.pairs,
            lambda p: (p.high.forward_ms - p.low.forward_ms)
            / (p.high.budget - p.low.budget)
            if p.high.padded == p.low.padded else None,
        )
        intra = same_graph or 0.0
        graph = directional_median(
            self.pairs,
            lambda p: (
                p.high.forward_ms - p.low.forward_ms
                - intra * (p.high.budget - p.low.budget)
            ) / (p.high.padded - p.low.padded)
            if p.high.padded - p.low.padded >= 24 else None,
        )
        sampling = directional_median(
            self.pairs,
            lambda p: (p.high.sampling_ms - p.low.sampling_ms)
            / (p.high.budget - p.low.budget),
        )
        if graph is None or sampling is None:
            self._fit = None
        else:
            support = [x for p in self.pairs for x in (p.low, p.high)]
            self._fit = (
                graph, intra + sampling,
                min(x.padded for x in support), max(x.padded for x in support),
                min(x.budget for x in support), max(x.budget for x in support),
            )
        return self._fit

    def price(
        self,
        load: "MixedLoad",
        padded: np.ndarray,
        budgets: np.ndarray,
        prior: np.ndarray,
        history: deque[MixedTiming],
    ) -> np.ndarray | None:
        fit = self._fit_pairs()
        if fit is None or len(prior) <= 1:
            return None
        group = [x for x in reversed(history) if similar_load(x.load, load)][:17]
        if len(group) < 5:
            return None
        graph, draft, pad_lo, pad_hi, budget_lo, budget_hi = fit
        in_range = (
            (padded >= pad_lo) & (padded <= pad_hi)
            & (budgets >= budget_lo) & (budgets <= budget_hi)
        )
        edges = in_range[:-1] & in_range[1:]
        if not edges.any():
            return None
        # Apply measured differences only over the observed range. Preserve the
        # static changes outside that range, including graph/eager transitions.
        differences = np.where(
            edges, graph * np.diff(padded) + draft * np.diff(budgets),
            np.diff(prior),
        )
        curve = np.r_[0.0, np.cumsum(differences)]
        # Anchor to a nearby observed load at the median sampled graph/budget.
        # Normalizing each sample to this anchor keeps the level independent of
        # which budgets happened to be selected by the preceding decisions.
        anchor = int(np.argmin(
            abs(padded - median(x.padded for x in group))
            + abs(budgets - median(x.budget for x in group))
            + (~in_range) * (padded[-1] + budgets[-1] + 1)
        ))
        anchor_ms = median(
            x.forward_ms + x.sampling_ms
            + graph * (padded[anchor] - x.padded)
            + draft * (budgets[anchor] - x.budget)
            for x in group
        )
        return np.maximum(curve - curve[anchor] + anchor_ms, 0.01)
