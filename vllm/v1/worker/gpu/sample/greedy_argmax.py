# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _argmax_partial(
    X,
    PV,
    PI,
    N: tl.constexpr,
    SX: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + row.to(tl.int64) * SX + col, col < N, float("-inf"))
    value = value.to(tl.float32)
    # NaN breaks tl.argmax index bounds, as in the rejection sampler.
    value = tl.where(value != value, float("-inf"), value)
    index = tl.argmax(value, axis=0)
    tl.store(PV + row * SPLITS + part, tl.max(value, axis=0))
    tl.store(PI + row * SPLITS + part, part * BLOCK + index)


@triton.jit
def _argmax_finish(PV, PI, OUT, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(PV + row * SPLITS + col, col < SPLITS, float("-inf"))
    part = tl.argmax(value, axis=0)
    tl.store(OUT + row, tl.load(PI + row * SPLITS + part).to(tl.int64))


def greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Like `logits.argmax(dim=-1)`, but treats NaNs as -inf on every path.
    Ties resolve to the first index.
    """
    if (
        not (logits.is_cuda or logits.is_xpu)
        or logits.dtype not in (torch.bfloat16, torch.float32)
        or logits.ndim != 2
        or logits.stride(1) != 1
        or logits.shape[1] < 4096
    ):
        return logits.masked_fill(logits.isnan(), float("-inf")).argmax(dim=-1)
    return greedy_argmax_triton(logits)


def greedy_argmax_triton(logits: torch.Tensor) -> torch.Tensor:
    """Reduce contiguous vocabulary rows without an intermediate logits copy."""
    rows, vocab = logits.shape
    out = torch.empty(rows, dtype=torch.int64, device=logits.device)
    if rows == 0:
        return out
    block = 4096
    splits = triton.cdiv(vocab, block)
    values = torch.empty((rows, splits), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, splits), dtype=torch.int32, device=logits.device)
    _argmax_partial[(rows, splits)](
        logits, values, indices, vocab, logits.stride(0), splits, block, num_warps=4
    )
    _argmax_finish[(rows,)](
        values, indices, out, splits, triton.next_power_of_2(splits), num_warps=1
    )
    return out


@triton.jit
def _greedy_bias_partial(
    X,
    B,
    PV,
    PI,
    N: tl.constexpr,
    SX: tl.constexpr,
    SB: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X + row * SX + col, col < N, 0).to(tl.float32)
    b = tl.load(B + row * SB + col, col < N, 0).to(tl.float32)
    value = (a + b).to(X.dtype.element_ty).to(tl.float32)
    value = tl.where((col < N) & (value == value), value, float("-inf"))
    index = tl.argmax(value, axis=0)
    tl.store(PV + row * SPLITS + part, tl.max(value, axis=0))
    tl.store(PI + row * SPLITS + part, part * BLOCK + index)


def greedy_bias_argmax(base: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Add BF16 Markov bias and find the greedy token without a dense temporary."""
    if (
        base.dtype != torch.bfloat16
        or bias.dtype != base.dtype
        or base.stride(-1) != 1
        or bias.stride(-1) != 1
        or base.shape[0] == 0
    ):
        return greedy_argmax(base + bias)
    rows, vocab = base.shape
    block = 4096 if rows >= 64 else 2048
    splits = triton.cdiv(vocab, block)
    out = torch.empty(rows, dtype=torch.int64, device=base.device)
    values = torch.empty((rows, splits), dtype=torch.float32, device=base.device)
    indices = torch.empty((rows, splits), dtype=torch.int32, device=base.device)
    _greedy_bias_partial[(rows, splits)](
        base, bias, values, indices, vocab, base.stride(0), bias.stride(0),
        splits, block, num_warps=4,
    )
    _argmax_finish[(rows,)](
        values, indices, out, splits, triton.next_power_of_2(splits), num_warps=1,
    )
    return out
