# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.sched.load_aware import LoadAwareScheduler, Scheduler


class TestLoadAware(unittest.TestCase):
    def setUp(self):
        self.s = s = object.__new__(LoadAwareScheduler)
        s._short_limit = 1024
        s.deepinfer_separate_prefill_decode = False
        s.waiting, s.async_kv_waiting, s.kv_holding_waiting = [], [], []
        s.running, s.requests = [], {}
        s._reset_load()

    def step(self, *arrivals, admitted=(), throttle=False):
        s = self.s
        s.waiting = [
            SimpleNamespace(num_tokens=n, num_computed_tokens=0) for n in arrivals
        ]
        result = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(prompt_len=n) for n in admitted]
        )
        observed = []

        def base(flag):
            self.assertEqual(flag, throttle)
            observed.append(s.deepinfer_separate_prefill_decode)
            return result

        with patch.object(Scheduler, "schedule", side_effect=base):
            self.assertIs(s.schedule(throttle), result)
        self.assertFalse(s.deepinfer_separate_prefill_decode)
        self.assertEqual(observed, [s.load_split])
        return s.load_split

    def test_short_long_short(self):
        self.assertTrue(self.step(100, 1024, throttle=True))
        self.s._deepinfer_decode_steps = 5
        self.assertFalse(self.step(17, 1025))
        self.assertEqual(self.s._deepinfer_decode_steps, 0)
        for _ in range(32):
            self.assertFalse(self.step())
        self.assertFalse(self.step(80, admitted=[80] * 15))
        self.assertFalse(self.step(81, admitted=[81]))
        self.assertTrue(self.step(90))
        self.assertTrue(self.s.load_switched)
        self.s._deepinfer_decode_steps = 6
        self.assertTrue(self.step(100))
        self.assertEqual(self.s._deepinfer_decode_steps, 6)

    def test_alternating_and_chunk(self):
        for _ in range(18):
            self.assertFalse(self.step(20, 3000, admitted=[20, 3000]))
        self.s.running = [SimpleNamespace(is_prefill_chunk=True, num_tokens=3000)]
        self.assertFalse(self.step(19, admitted=[22] * 16))
        self.assertFalse(self.step(21))
        self.assertEqual(self.s.load_short_count, 0)

    def test_overflow_and_kv_resume(self):
        self.assertTrue(self.step(*([15] * 9), admitted=[15] * 8 + [1500]))
        self.assertFalse(self.step(50))
        self.s._reset_load()
        self.s.kv_holding_waiting = [
            SimpleNamespace(num_tokens=4000, num_computed_tokens=2048)
        ]
        self.assertFalse(self.step(42))

    def test_warmup_and_exception(self):
        self.assertFalse(self.step(2048))
        with patch.object(Scheduler, "add_request") as add:
            self.s.add_request("new")
            add.assert_called_once_with("new")
        self.assertTrue(self.step(300))
        with patch.object(Scheduler, "schedule", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.s.schedule()
        self.assertFalse(self.s.deepinfer_separate_prefill_decode)


if __name__ == "__main__":
    unittest.main()
