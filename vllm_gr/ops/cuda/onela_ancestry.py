# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve fixed-width Beam parents once per OneLA Decode step."""

import torch
import triton
import triton.language as tl


@triton.jit
def _resolve_parents(
    Parents,
    Active,
    Written,
    Paths,
    Error,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    STEP: tl.constexpr,
    INVALID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    beam = tl.arange(0, BLOCK)
    active = tl.load(Active + beam, beam < WIDTH, other=False)
    valid = active
    row = beam
    # Selection row 0 came from Prefill. Row t selects an input from t-1.
    for i in tl.static_range(STEP, 0, -1):
        parent = tl.load(Parents + i * WIDTH + row, valid, other=0)
        valid = valid & (parent >= 0) & (parent < WIDTH)
        valid = tl.load(Written + (i - 1) * WIDTH + parent, valid, other=False)
        tl.store(Paths + beam * SLOTS + (i - 1), tl.where(valid, parent, -1), beam < WIDTH)
        row = parent
    if STEP < SLOTS:
        tl.store(Written + STEP * WIDTH + beam, valid, beam < WIDTH)
    if tl.max((active & ~valid).to(tl.int32), 0):
        # Propagate through the asynchronous Beam error channel and mask
        # invalid live branches before they can read unwritten records.
        tl.store(Error, INVALID)
        tl.store(Active + beam, valid, beam < WIDTH)


def resolve_onela_parents(
    parents: torch.Tensor,
    active: torch.Tensor,
    written: torch.Tensor,
    paths: torch.Tensor,
    error: torch.Tensor,
    step: int,
    invalid: int,
) -> torch.Tensor:
    """Resolve [1, T, W] direct links into [1, W, step] history indices."""
    slots, width = written.shape
    if (
        not 0 <= step <= slots
        or width < 1
        or active.shape != (1, width)
        or parents.shape != (1, slots + 2, width)
        or paths.shape != (1, width, slots)
        or error.shape != (1,)
        or not active.is_cuda
        or any(
            x.device != active.device or not x.is_contiguous()
            for x in (parents, active, written, paths, error)
        )
        or active.dtype != torch.bool
        or written.dtype != torch.bool
        or any(x.dtype != torch.int32 for x in (parents, paths, error))
    ):
        raise ValueError("Invalid OneLA parent history or step")
    if step == 0:
        if slots:
            written[0].copy_(active[0])
    else:
        with torch.accelerator.device_index(active.get_device()):
            _resolve_parents[(1,)](
                parents,
                active,
                written,
                paths,
                error,
                width,
                slots,
                step,
                invalid,
                triton.next_power_of_2(width),
            )
    return paths[:, :, :step]
