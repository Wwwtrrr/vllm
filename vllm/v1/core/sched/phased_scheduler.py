# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request


class PhasedScheduler(Scheduler):
    """Finish the admitted batch's prompts before decoding it to completion.

    For synchronous offline inference. Requests that finish prefill early keep
    their runner slots, KV, first sampled token and proposed draft tokens.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (
            self.scheduler_config.async_scheduling
            or self.connector is not None
            or self.use_pp
            or self.parallel_config.data_parallel_size != 1
        ):
            raise ValueError(
                "PhasedScheduler requires synchronous scheduling, PP=DP=1 "
                "and no KV transfer connector."
            )
        self._sealed = False
        self._prefilling = False

    def _needs_no_more_steps(self, request: Request) -> bool:
        if self._prefilling and not request.is_prefill_chunk:
            return True
        return super()._needs_no_more_steps(request)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if not self.running:
            self._sealed = False
        elif not self.waiting or self.pause_state != PauseState.UNPAUSED:
            self._sealed = True

        self._prefilling = not self._sealed or any(
            req.is_prefill_chunk for req in self.running
        )
        previous = self.pause_state
        if self._sealed and previous == PauseState.UNPAUSED:
            self._pause_state = PauseState.PAUSED_NEW
        try:
            # Prefill throttling relies on a decode advancing the engine step.
            # While decodes are held here, deferring both would stall forever.
            output = super().schedule(throttle_prefills=False)
        finally:
            self._pause_state = previous
            self._prefilling = False

        # Drain a smaller batch under KV pressure. Waiting for a slot held
        # by a request paused at its first token would otherwise deadlock.
        if self.running and (
            len(self.running) >= self.max_num_active_reqs
            or self.prefill_kv_stopped
            or not output.total_num_scheduled_tokens
        ):
            self._sealed = True
        return output
