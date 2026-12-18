# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque

import numpy as np
import pytest

from vllm.v1.worker.gpu.spec_decode.deepinfer_mixed import MixedLoad
from vllm.v1.worker.gpu.spec_decode.mixed_budget_increments import (
    MixedBudgetIncrements,
    MixedTiming,
)


def timing(load, padded, budget):
    return MixedTiming(load, padded, budget, 100 + padded * .12 + budget * .01, 15 + budget * .02)


def test_matched_pairs_recover_graph_and_per_draft_cost():
    model = MixedBudgetIncrements()
    low, high, same_graph = (192, 80), (256, 144), (256, 112)
    load = MixedLoad(32, 90, 150, 8100, 31)
    hist = deque()
    for padded, budget in (low, high, same_graph, high, low) * 6:
        x = timing(load, padded, budget)
        model.observe(x)
        hist.append(x)
    prior = np.array([110., 114., 120., 125., 140.])
    budgets = np.array([64, 80, 112, 144, 160])
    padded = np.array([176, 192, 256, 256, 272])
    prices = model.price(load, padded, budgets, prior, hist)
    # 64 additional padded tokens and 32 extra draft positions.
    assert prices[2] - prices[1] == pytest.approx(64 * .12 + 32 * .03)
    assert prices[3] - prices[2] == pytest.approx(32 * .03)
    assert prices[1] - prices[0] == pytest.approx(4.)
    assert prices[4] - prices[3] == pytest.approx(15.)
    assert model.price(MixedLoad(32, 400, 150), padded, budgets, prior, hist) is None


def test_single_direction_or_different_workload_cannot_calibrate():
    model = MixedBudgetIncrements()
    load = MixedLoad(28, 100, 150, 10000, 27)
    hist = deque()
    for budget in range(16, 256, 32):
        x = timing(load, 128 + budget, budget)
        model.observe(x)
        hist.append(x)
    for _ in range(10):
        model.observe(timing(MixedLoad(28, 101, 150, 85000, 27), 128, 32))
    costs = np.array([10., 11.])
    assert model.price(load, np.array([128, 192]), np.array([16, 80]), costs, hist) is None
