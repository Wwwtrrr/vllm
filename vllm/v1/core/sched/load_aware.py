# SPDX-License-Identifier: Apache-2.0
"""Opt-in prefill scheduling for synchronous single-replica DSpark runs."""

from itertools import islice

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request


class LoadAwareScheduler(Scheduler):
    """Run split 7/10 on cheap prompts, native mixed scheduling under load.

    Inspect only a bounded prefix of each FCFS queue. A long prompt must
    immediately release the split restriction, even before its admission.
    Measure recovery in new requests, not engine iterations: one chunked
    prefill or a long decode tail must not count as a burst of short work.
    """

    lookahead = 8
    recovery_requests = 16

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            self.parallel_config.data_parallel_size != 1
            or self.use_pp
            or self.scheduler_config.async_scheduling
            or self.scheduler_config.prefill_schedule_interval != 1
            or self.policy != SchedulingPolicy.FCFS
            or self.deepinfer_separate_prefill_decode
        ):
            raise ValueError(
                "LoadAwareScheduler requires DP=PP=1, synchronous FCFS, "
                "prefill_schedule_interval=1 and no forced split."
            )
        self._deepinfer_prefill_intervals = (7, 10)
        self._short_limit = self.max_num_scheduled_tokens // 2
        self._reset_load()

    def _reset_load(self) -> None:
        self.load_short_count = 0
        self.load_long = False
        self._recovering = False
        self.load_split = True
        self.load_switched = False
        self._deepinfer_decode_steps = 0

    def add_request(self, request: Request) -> None:
        # A drained engine starts a fresh epoch (e.g. after warmup).
        if not self.requests:
            self._reset_load()
        super().add_request(request)

    def _long_prefill_pending(self) -> bool:
        for queue in (self.kv_holding_waiting, self.waiting, self.async_kv_waiting):
            if queue and any(
                req.num_tokens - req.num_computed_tokens > self._short_limit
                for req in islice(queue, self.lookahead)
            ):
                return True
        return any(
            req.is_prefill_chunk and req.num_tokens > self._short_limit
            for req in self.running
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.load_long = self._long_prefill_pending()
        if self.load_long:
            self.load_short_count = 0
            self._recovering = True
        elif self.load_short_count >= self.recovery_requests:
            self._recovering = False
        split = not self._recovering
        self.load_switched = split != self.load_split
        if self.load_switched:
            self._deepinfer_decode_steps = 0
        self.load_split = split
        self.deepinfer_separate_prefill_decode = split
        try:
            out = super().schedule(throttle_prefills)
        finally:
            self.deepinfer_separate_prefill_decode = False

        # Count admissions even if they came from beyond the peeked prefix.
        # Repeated scheduling of the same running request is not an admission.
        for req in out.scheduled_new_reqs:
            if req.prompt_len > self._short_limit:
                self.load_short_count = 0
                self._recovering = True
            elif self.load_short_count < self.recovery_requests:
                self.load_short_count += 1
        return out
