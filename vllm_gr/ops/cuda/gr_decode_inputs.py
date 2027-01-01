# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind compact Decode rows from capacity-strided device state."""

import triton
import triton.language as tl

# mypy: disable-error-code="misc,no-untyped-def"


@triton.jit(do_not_specialize=["step", "batch", "width"])
def bind_decode(
    Rows,
    Initialized,
    Finished,
    Errors,
    Generated,
    Steps,
    Active,
    Tokens,
    Sequence,
    Positions,
    OutMask,
    OutTokens,
    OutPositions,
    OutStep,
    Prefix,
    Lengths,
    Offsets,
    step,
    batch,
    width,
    ERROR: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    SEQ_ROW: tl.constexpr,
    SEQ_BEAM: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    PREFIX_ROW: tl.constexpr,
    COLS: tl.constexpr,
):
    # One program owns the batch, including its shared Decode step and offsets.
    request = tl.arange(0, BATCH_BLOCK)
    valid = request < batch
    row = tl.load(Rows + request, valid, other=0)
    initialized = tl.load(Initialized + row, valid, other=False)
    finished = tl.load(Finished + row, valid, other=False)
    error = tl.load(Errors + row, valid, other=0)
    wrong_step = (tl.load(Steps + row, valid, other=0) != step) | (
        tl.load(Generated + row, valid, other=0) != step + 1
    )
    mismatch = ~finished & (error == 0) & (~initialized | wrong_step)
    error = tl.where(mismatch, ERROR, error)
    running = initialized & ~finished & (error == 0)
    tl.store(Errors + row, error, valid)
    stopped = tl.sum((valid & ~running).to(tl.int32), 0)
    tl.store(OutStep, tl.where(stopped == 0, step, -1))

    # Every beam in a request has the same physical suffix length, including
    # pruned beams. Scan just the requests and expand to compact beam offsets.
    length = tl.where(running, step + 1, 1)
    start = (tl.cumsum(length, 0) - length) * width
    tl.store(Offsets, 0)
    for base in tl.range(0, width, BLOCK):
        beam = base + tl.arange(0, BLOCK)
        mask = valid[:, None] & (beam[None, :] < width)
        src = row[:, None] * CAPACITY + beam[None, :]
        dst = request[:, None] * width + beam[None, :]
        live = running[:, None] & tl.load(Active + src, mask, other=False)
        tl.store(OutMask + dst, live, mask)
        tl.store(OutTokens + dst, tl.load(Tokens + src, live, other=0), mask)
        tl.store(OutPositions + dst, tl.load(Positions + dst, live, other=0), mask)
        for col in tl.static_range(COLS):
            pos = row[:, None] * SEQ_ROW + beam[None, :] * SEQ_BEAM + col
            token = tl.load(Sequence + pos, live & (col <= step) & (col < SEQ_LEN), other=-1)
            tl.store(Prefix + dst * PREFIX_ROW + col, token, mask)
        tl.store(Lengths + dst, length[:, None], mask)
        end = start[:, None] + (beam[None, :] + 1) * length[:, None]
        tl.store(Offsets + dst + 1, end, mask)
