# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.spec_decode.speculator_config import DraftModelSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class LEagleSpeculatorConfig(DraftModelSpeculatorConfig):
    base_method = "leagle"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.leagle.speculator.LEagleSpeculator"
    )
    supported_options = frozenset({"leagle_lm_head_quantization"})
    uses_target_hidden_states = True

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> None:
        raise ValueError("method='leagle' requires a LEAGLE checkpoint model")

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        assert spec.draft_model_config is not None
        hf_config = spec.draft_model_config.hf_config
        if not hasattr(hf_config, "leagle_config"):
            raise ValueError("method='leagle' requires a LEAGLE speculators checkpoint")
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = getattr(
                hf_config, "leagle_trained_speculative_tokens", None
            )

    @property
    def uses_aux_hidden_states(self) -> bool:
        return True

    @property
    def num_lookahead_tokens(self) -> int:
        return self.num_speculative_tokens

    def hash_factors(self) -> list[Any]:
        draft = self.spec_config.draft_model_config
        config = getattr(draft.hf_config, "leagle_config", {}) if draft else {}
        return [
            config.get(key)
            for key in (
                "candidate_head",
                "candidate_head_rank",
                "candidate_head_top_k",
                "candidate_rerank",
            )
        ]
