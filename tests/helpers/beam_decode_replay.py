# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Observe startup capture and per-step Beam Decode replay in the worker process."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    import torch


@contextmanager
def record_decode_graphs(
    fallback_size: int | None = None,
) -> Iterator[dict[int, torch.cuda.CUDAGraph]]:
    """Save the native CUDA objects when each startup capture completes."""
    from vllm_gr.v1.worker.cuda.beam_decode_graph import (
        BeamDecodeCaptureUnsupported,
        BeamDecodeGraph,
    )

    capture = BeamDecodeGraph.capture
    graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def record(graph: Any, *args: Any, **kwargs: Any) -> None:
        size = graph.signature.batch_size
        if size == fallback_size:
            raise BeamDecodeCaptureUnsupported("Simulated unsupported batch size")
        capture(graph, *args, **kwargs)
        entry = graph.wrapper.concrete_cudagraph_entries[graph.descriptor]
        assert entry.cudagraph is not None
        graphs[size] = entry.cudagraph

    with patch.object(BeamDecodeGraph, "capture", record):
        yield graphs


@contextmanager
def check_decode_replay(
    size: int, width: int, budget: int, expected: torch.cuda.CUDAGraph | None
) -> Iterator[list[torch.Tensor]]:
    """Observe the native graph launched by each Decode, excluding selection graphs."""
    import torch

    from vllm_gr.v1.worker.cuda.beam_decode_graph import (
        BeamDecodeGraph,
        BeamDecodeGraphSignature,
    )
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    prefill = CudaStageHooksV2.prefill_logits
    decode = CudaStageHooksV2.decode_logits
    replay = torch.cuda.CUDAGraph.replay
    logits: list[torch.Tensor] = []

    def observe_prefill(*args: Any, **kwargs: Any) -> torch.Tensor:
        result = prefill(*args, **kwargs)
        assert not logits and result.shape[0] == size
        logits.append(result.detach().clone())
        return result

    def observe_decode(hooks: Any, owner: Any) -> torch.Tensor:
        step = len(logits) - 1
        metadata = owner.prepared.metadata
        assert metadata.decode_step == step
        assert metadata.is_last_stage == (step == budget - 2)
        launches: list[Any] = []

        def launch(native: Any) -> None:
            replay(native)
            launches.append(native)

        with patch.object(torch.cuda.CUDAGraph, "replay", launch):
            result = decode(hooks, owner)
        if expected is None:
            assert not launches
        else:
            # BeamDecodeGraph itself is a shared registry across all batch sizes.
            # Check the actual CUDA object across steps, sessions and budgets.
            (native,) = launches
            assert owner.graph.signature == BeamDecodeGraphSignature(size, width, size * width)
            assert native is expected
        assert result is not None and result.shape[0] == size * width
        logits.append(result.detach().clone())
        return result

    with (
        patch.object(
            BeamDecodeGraph, "capture", side_effect=AssertionError("Online Decode capture")
        ),
        patch.object(CudaStageHooksV2, "prefill_logits", observe_prefill),
        patch.object(CudaStageHooksV2, "decode_logits", observe_decode),
    ):
        yield logits
    assert len(logits) == budget
