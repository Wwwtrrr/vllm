# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def draft_sampling_cutoff(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get the stable DeepInfer top-p then top-k prefix and its normalizer."""
    vocab_size = logits.size(1)
    greedy = temperature == 0
    scaled = logits.float() / torch.where(greedy, 1.0, temperature)[:, None]
    ordered, token_ids = scaled.sort(dim=1, descending=True, stable=True)
    shifted = ordered - ordered[:, :1]
    mass = shifted.exp().cumsum(dim=1)
    # Include the token that crosses the nucleus threshold.
    budget = top_p[:, None] * mass[:, -1:]
    nucleus = (mass[:, :-1] < budget).sum(dim=1) + 1
    nucleus = torch.where(top_p < 1, nucleus, vocab_size)
    # k=-1 and k>=vocab_size disable top-k.
    top_k = torch.where(top_k < 0, vocab_size, top_k.clamp(1, vocab_size))
    last = torch.where(greedy, 0, torch.minimum(nucleus, top_k) - 1)[:, None]
    return (
        scaled,
        ordered.gather(1, last),
        token_ids.gather(1, last),
        ordered[:, :1],
        mass.gather(1, last).log(),
    )


def deepinfer_draft_logprobs(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Return normalized proposal log probabilities in vocabulary order."""
    scaled, cutoff, cutoff_id, maximum, log_mass = draft_sampling_cutoff(
        logits, temperature, top_k, top_p
    )
    vocab_ids = torch.arange(logits.size(1), device=logits.device)
    keep = (scaled > cutoff) | ((scaled == cutoff) & (vocab_ids <= cutoff_id))
    return ((scaled - maximum) - log_mass).masked_fill_(~keep, float("-inf"))
