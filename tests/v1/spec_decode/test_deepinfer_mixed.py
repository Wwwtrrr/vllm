# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
import pytest

from vllm.v1.worker.gpu.spec_decode import adaptive_verification, deepinfer
from vllm.v1.worker.gpu.spec_decode.deepinfer_mixed import MixedBatchCosts, MixedLoad


def dispatch(_n, tokens, *_args, **_kwargs):
    return SimpleNamespace(
        cg_mode=SimpleNamespace(name="PIECEWISE"),
        num_tokens=4 if tokens <= 4 else 8,
    )


def policy():
    m = MixedBatchCosts()
    m.configure(16, 8, dispatch, [(4, 10), (8, 14), (16, 30)], [(1, 2), (4, 2)])
    return m


class Event:
    def __init__(self, ms, ready=True):
        self.ms = ms
        self.ready = ready

    def query(self):
        return self.ready

    def record(self):
        pass

    def elapsed_time(self, end):
        assert end.ready
        return self.ms


def events(ms=50, ready=True):
    return SimpleNamespace(
        forward_start=Event(ms),
        forward_end=Event(0),
        drafter_start=Event(5),
        drafter_end=Event(0, ready),
    )


def batch(padded=4):
    return SimpleNamespace(
        num_reqs=2,
        num_tokens=4,
        num_tokens_after_padding=padded,
        is_prefilling_np=np.array([False, True]),
    )


def test_pricing_follows_actual_mixed_dispatch_and_async_completion():
    m = policy()
    load = MixedLoad(2, 2, 7)
    np.testing.assert_allclose(m.prices(load, 3, 6), [12, 12, 16, 16, 16, 16, 18])
    e = events(ready=False)
    for _ in range(5):
        m.select(load, 3, 1, 12.0)
        assert m.begin(batch(), "PIECEWISE")
        assert m.finish(e)
    assert m.prices(load, 3, 1)[1] == 12
    e.drafter_end.ready = True
    np.testing.assert_allclose(m.prices(load, 3, 2), [55, 55, 59])
    assert m.counters["observations"] == 5
    # Eager mode has not collected samples. It retains its own cold prior.
    assert m.prices(load, 9, 0)[0] == 18
    assert np.all(np.diff(m.prices(load, 3, 11)) >= 0)


def test_never_train_on_mismatched_or_nonfinite_timings():
    m = policy()
    load = MixedLoad(2, 2, 7)
    for b, mode in [(batch(8), "PIECEWISE"), (batch(), "NONE")]:
        m.select(load, 3, 1, 12.0)
        assert not m.begin(b, mode)
    m.select(load, 3, 1, 12.0)
    assert m.begin(batch(), "PIECEWISE")
    assert m.finish(events(ms=np.nan))
    m.retire()
    assert m.counters["invalid"] == 1
    assert m.counters["mismatch"] == 2
    assert not m.counters["observations"]


def test_separate_from_decode_history(monkeypatch):
    monkeypatch.setattr(deepinfer, "StepTimingEvents", events)
    c = deepinfer.DeepInferVerificationCosts(mixed_online_costs=True)
    c.mixed = policy()
    c.graph_sizes = [4]
    c.target_ms = np.ones(5)
    c.mixed.select(MixedLoad(2, 2, 7), 3, 1, 12.0)
    c.begin_forward(batch(), False, mode="PIECEWISE")
    c.end_forward()
    c.begin_sample()
    c.end_sample()
    c._retire()
    assert c.mixed.counters["observations"] == 1
    assert not c._forwards and not c._samplers
    b = batch()
    b.is_prefilling_np[:] = False
    c.begin_forward(b, True, mode="FULL")
    c.end_forward()
    c.begin_sample()
    c.end_sample()
    c._retire()
    assert len(c._forwards) == len(c._samplers) == 1
    assert c.mixed.counters["observations"] == 1


@pytest.mark.parametrize("online,expected", [(True, 4), (False, 3)])
def test_mixed_budget_uses_own_price_and_preserves_static_path(
    online, expected, monkeypatch
):
    group = SimpleNamespace(broadcast_object=lambda obj, src: obj)
    monkeypatch.setattr(adaptive_verification, "get_tp_group", lambda: group)
    cls = adaptive_verification.AdaptiveVerificationManager
    a = cls.__new__(cls)
    a.req_states = SimpleNamespace(
        req_id_to_index={"decode": 0, "chunk": 1},
        num_computed_prefill_tokens=np.array([5, 0]),
        num_computed_tokens_np=np.array([8, 0]),
        prefill_len=SimpleNamespace(np=np.array([5, 10])),
    )
    a.online_costs = deepinfer.DeepInferVerificationCosts()
    if online:
        a.online_costs.mixed = policy()
    a.num_speculative_steps = 2
    a.num_bonus_tokens = 1
    a._max_total_logits = 32
    a.collect_budget_stats = True
    a._throughput_tolerance = 0.0
    a.short_draft_width = None
    a.deepinfer_history = None
    a._stale_idx = 0
    a._stale_confidences = [SimpleNamespace(np=np.full((2, 2), 0.4))]
    a.cost_tables = a.mixed_cost_tables = (
        np.zeros(3), np.array([1, 1, 1, 1, 10, 12])
    )
    result = a.get_num_tokens({"decode": 3, "chunk": 2}, {"decode": [1, 2]})
    assert result == expected
    assert a._batch_budget[-1] == expected - 3
