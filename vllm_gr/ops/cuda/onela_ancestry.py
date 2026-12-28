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
    request = tl.program_id(0)
    batch = tl.num_programs(0)
    Parents += request * (SLOTS + 2) * WIDTH
    Active += request * WIDTH
    Paths += request * WIDTH * SLOTS
    # The write mask follows the step-major layout of the layer records.
    Written += request * WIDTH
    beam = tl.arange(0, BLOCK)
    active = tl.load(Active + beam, beam < WIDTH, other=False)
    valid = active
    row = beam
    # Selection row 0 came from Prefill. Row t selects an input from t-1.
    for i in tl.static_range(STEP, 0, -1):
        parent = tl.load(Parents + i * WIDTH + row, valid, other=0)
        valid = valid & (parent >= 0) & (parent < WIDTH)
        valid = tl.load(Written + (i - 1) * batch * WIDTH + parent, valid, other=False)
        tl.store(Paths + beam * SLOTS + (i - 1), tl.where(valid, parent, -1), beam < WIDTH)
        row = parent
    if STEP < SLOTS:
        tl.store(Written + STEP * batch * WIDTH + beam, valid, beam < WIDTH)
    if tl.max((active & ~valid).to(tl.int32), 0):
        # Propagate through the asynchronous Beam error channel and mask
        # invalid live branches before they can read unwritten records.
        tl.store(Error + request, INVALID)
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
    """Resolve [B, T, W] direct links into request-local [B, W, step] indices."""
    if paths.ndim != 3:
        raise ValueError("Invalid OneLA path shape")
    batch, width, slots = paths.shape
    if (
        not 0 <= step <= slots
        or min(batch, width) < 1
        or active.shape != (batch, width)
        or parents.shape != (batch, slots + 2, width)
        or written.shape != (slots * batch, width)
        or error.shape != (batch,)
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
            written[:batch].copy_(active)
    else:
        with torch.accelerator.device_index(active.get_device()):
            _resolve_parents[(batch,)](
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
