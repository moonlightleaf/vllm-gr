# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Resolve request-local Beam parents once per OneLA Decode step."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["step", "slots", "input_width"])
def _resolve_parents(
    Parents,
    Active,
    Written,
    Paths,
    Error,
    Progress,
    DEPTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    input_width,
    slots,
    step,
    INVALID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    batch = tl.num_programs(0)
    Parents += request * (slots + 2) * CAPACITY
    Active += request * input_width
    if request == 0:
        tl.store(Progress, step)
        tl.store(Progress + 1, slots)
    Paths += request * CAPACITY * DEPTH
    # The write mask follows the step-major layout of the layer records.
    Written += request * CAPACITY
    beam = tl.arange(0, BLOCK)
    active = tl.load(Active + beam, beam < input_width, other=False)
    valid = active
    row = beam
    # Selection row 0 came from Prefill. Row t selects an input from t-1.
    for offset in tl.range(step):
        i = step - offset
        parent = tl.load(Parents + i * CAPACITY + row, valid, other=0)
        valid = valid & (parent >= 0) & (parent < CAPACITY)
        valid = tl.load(Written + (i - 1) * batch * CAPACITY + parent, valid, other=False)
        tl.store(Paths + beam * DEPTH + (i - 1), tl.where(valid, parent, -1), beam < CAPACITY)
        row = parent
    if step < slots:
        # Clear the tail left by a wider session before any child can read it.
        tl.store(Written + step * batch * CAPACITY + beam, valid, beam < CAPACITY)
    if tl.max((active & ~valid).to(tl.int32), 0):
        # Propagate through the asynchronous Beam error channel and mask
        # invalid live branches before they can read unwritten records.
        tl.store(Error + request, INVALID)
        tl.store(Active + beam, valid, beam < input_width)


def resolve_onela_parents(
    parents: torch.Tensor,
    active: torch.Tensor,
    written: torch.Tensor,
    paths: torch.Tensor,
    error: torch.Tensor,
    step: int,
    invalid: int,
    *,
    progress: torch.Tensor,
) -> None:
    """Write request-local ancestors and publish [step, writable slots] in place."""
    if paths.ndim != 3 or parents.ndim != 3 or active.ndim != 2:
        raise ValueError("Invalid OneLA path shape")
    batch, capacity, depth = paths.shape
    input_width = active.size(1)
    slots = parents.size(1) - 2
    if (
        not 0 <= step <= slots <= depth
        or batch < 1
        or active.size(0) != batch
        or not 1 <= input_width <= capacity
        or parents.shape != (batch, slots + 2, capacity)
        or written.shape != (depth * batch, capacity)
        or error.shape != (batch,)
        or progress.shape != (2,)
        or not active.is_cuda
        or any(
            x.device != active.device or not x.is_contiguous()
            for x in (parents, active, written, paths, error, progress)
        )
        or active.dtype != torch.bool
        or written.dtype != torch.bool
        or any(x.dtype != torch.int32 for x in (parents, paths, error, progress))
    ):
        raise ValueError("Invalid OneLA parent history or step")
    with torch.accelerator.device_index(active.get_device()):
        _resolve_parents[(batch,)](
            parents,
            active,
            written,
            paths,
            error,
            progress,
            depth,
            capacity,
            input_width,
            slots,
            step,
            invalid,
            triton.next_power_of_2(capacity),
        )
