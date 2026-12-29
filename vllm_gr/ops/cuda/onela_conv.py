# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Four-tap GDN Decode convolution over shared prompt and Beam history."""

import torch
import triton
import triton.language as tl


@triton.jit
def _onela_conv_kernel(
    Raw,
    Weight,
    Bias,
    Tail,
    PromptSlots,
    num_slots,
    Log,
    Ancestors,
    Active,
    Out,
    batch,
    width,
    capacity,
    Progress,
    depth,
    stride_raw,
    stride_weight_c,
    stride_weight_t,
    stride_tail_b,
    stride_tail_c,
    stride_tail_t,
    stride_path_b,
    stride_path_w,
    stride_path_t,
    stride_active_b,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Promote before multiplying by strides, including for large storage views.
    row = tl.program_id(0).to(tl.int64)
    request = row // width
    beam = row % width
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = c < CHANNELS
    dst = Out + row * CHANNELS + c
    if not tl.load(Active + request * stride_active_b + beam):
        tl.store(dst, 0.0, mask=mask)
        return

    # The standalone API passes the live path depth. Beam forward reuses
    # fixed-capacity views and reads the current depth from device storage.
    steps = depth if Progress is None else tl.load(Progress)
    slot = tl.load(PromptSlots + request).to(tl.int64)
    if (steps < 0) | (steps > depth) | ((steps < 3) & ((slot <= 0) | (slot >= num_slots))):
        tl.store(dst, float("nan"), mask=mask)
        return
    if Bias is None:
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
    else:
        acc = tl.load(Bias + c, mask, other=0.0).to(tl.float32)
    weights = Weight + c * stride_weight_c
    weight_step = tl.cast(stride_weight_t, tl.int64)
    path = Ancestors + request * stride_path_b + beam * stride_path_w

    # Only the last three ancestors can contribute. Earlier Decode frames
    # retain their physical capacity even when selection changes the width.
    for tap in tl.static_range(3):
        step = tl.cast(steps, tl.int64) + tap - 3
        if step < 0:
            src = Tail + slot * stride_tail_b + c * stride_tail_c
            src += (step + 3) * stride_tail_t
        else:
            parent = tl.load(path + step * stride_path_t)
            if (parent < 0) | (parent >= capacity):
                tl.store(dst, float("nan"), mask=mask)
                return
            record = (step * batch + request) * capacity + parent
            src = Log + record * CHANNELS + c
        x = tl.load(src, mask, other=0.0)
        w = tl.load(weights + tap * weight_step, mask, other=0.0)
        # Match vLLM causal_conv1d_update: BF16 products, FP32 sum and SiLU.
        acc += x * w

    current = tl.load(Raw + row * stride_raw + c, mask, other=0.0)
    acc += current * tl.load(weights + 3 * weight_step, mask, other=0.0)
    tl.store(dst, (acc / (1 + tl.exp(-acc))).to(tl.bfloat16), mask=mask)


def onela_conv1d(
    raw: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tail: torch.Tensor,
    raw_history: torch.Tensor,
    ancestors: torch.Tensor,
    active: torch.Tensor,
    *,
    prompt_slots: torch.Tensor,
) -> torch.Tensor:
    """Apply depthwise convolution and SiLU to BF16 QKV rows [B * W, C].

    The native tail pool [pages, C, 3] and previous raw inputs
    [T, B, capacity, C] are read-only. Each prompt_slots[b] selects
    a non-null page in this layer's GDN group.
    The caller owns all history writes. Each ancestors[b, w, t]
    indexes a written row of raw_history[t, b] on the current branch. For
    DynamicBeamState use parent_history[:, :, 1:num_generated_tokens], which
    excludes the Prefill root. Direct parent links must be resolved first.

    Return fresh rows in request-major order. Inactive rows return zero
    without reading ancestors. An out-of-capacity index in a live window
    yields NaN for that row without reading another request's storage.
    """
    device = tail.device
    if not tail.is_cuda or any(t.device != device for t in (raw_history, ancestors, active)):
        raise ValueError("OneLA inputs must share one CUDA device")
    if (
        tail.dtype != torch.bfloat16
        or raw_history.dtype != torch.bfloat16
        or ancestors.dtype not in (torch.int32, torch.int64)
        or active.dtype != torch.bool
    ):
        raise ValueError("OneLA expects BF16 values, integer ancestors and a bool mask dtype")
    if active.ndim != 2 or raw_history.ndim != 4:
        raise ValueError("Invalid OneLA input shape")
    batch, width = active.shape
    if (
        prompt_slots.shape != (batch,)
        or prompt_slots.dtype != torch.int32
        or prompt_slots.device != device
        or not prompt_slots.is_contiguous()
    ):
        raise ValueError("Invalid OneLA convolution prompt slots")
    steps, _, capacity, channels = raw_history.shape
    if (
        min(batch, width, channels) < 1
        or (steps > 0 and capacity < 1)
        or raw_history.size(1) != batch
        or ancestors.shape != (batch, width, steps)
        or tail.ndim != 3
        or tail.size(0) < 2
        or tail.shape[1:] != (channels, 3)
    ):
        raise ValueError("Incompatible OneLA convolution shapes")
    if active.stride(1) != 1 or not raw_history.is_contiguous():
        raise ValueError("Invalid OneLA convolution strides")

    with torch.accelerator.device_index(tail.get_device()):
        return _onela_conv1d_bound(
            raw, weight, bias, tail, raw_history, ancestors, active, prompt_slots=prompt_slots
        )


def _onela_conv1d_bound(
    raw: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tail: torch.Tensor,
    raw_history: torch.Tensor,
    ancestors: torch.Tensor,
    active: torch.Tensor,
    *,
    prompt_slots: torch.Tensor,
    progress: torch.Tensor | None = None,
) -> torch.Tensor:
    """Check live inputs and launch with validated storage on the current device."""
    device = tail.device
    batch, width, steps = ancestors.shape
    # Bound layers reuse the entire log. Only the resolved path prefix is readable.
    capacity, channels = raw_history.size(2), raw_history.size(3)
    if (
        raw.device != device
        or weight.device != device
        or (bias is not None and bias.device != device)
    ):
        raise ValueError("OneLA inputs must share one CUDA device")
    if (
        raw.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or (bias is not None and bias.dtype != torch.bfloat16)
    ):
        raise ValueError("Invalid OneLA convolution dtype")
    if (
        raw.shape != (batch * width, channels)
        or weight.shape != (channels, 4)
        or (bias is not None and bias.shape != (channels,))
    ):
        raise ValueError("Incompatible OneLA convolution shapes")
    if raw.stride(1) != 1 or (bias is not None and not bias.is_contiguous()):
        raise ValueError("Invalid OneLA convolution strides")

    out = raw.new_empty(raw.shape)
    block = 256
    _onela_conv_kernel[(batch * width, triton.cdiv(channels, block))](
        raw,
        weight,
        bias,
        tail,
        prompt_slots,
        tail.size(0),
        raw_history,
        ancestors,
        active,
        out,
        batch,
        width,
        capacity,
        progress,
        steps,
        raw.stride(0),
        *weight.stride(),
        *tail.stride(),
        *ancestors.stride(),
        active.stride(0),
        CHANNELS=channels,
        BLOCK=block,
    )
    return out
