# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Observe startup capture and per-step Beam Decode replay in the worker process."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    import torch

    DecodeGraphs = dict[tuple[int, int, int], torch.cuda.CUDAGraph]


def _remember_graph(graphs: DecodeGraphs, graph: Any) -> None:
    sig = graph.signature
    key = sig.batch_size, sig.beam_width, sig.prefix_bucket
    entry = graph.wrapper.concrete_cudagraph_entries[graph.descriptor]
    assert key not in graphs and entry.cudagraph is not None
    graphs[key] = entry.cudagraph


@contextmanager
def record_decode_graphs(fallback: tuple[int, int] | None = None) -> Iterator[DecodeGraphs]:
    """Save native CUDA graphs from serving capture without retaining profiling objects."""
    from vllm_gr.v1.worker.cuda.beam_decode_graph import (
        BeamDecodeCaptureUnsupported,
        BeamDecodeGraph,
    )
    from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_resources as resources

    capture = BeamDecodeGraph.capture
    startup: Callable[..., bool] = resources.capture_multibatch_forward
    graphs: DecodeGraphs = {}

    def record(graph: Any, *args: Any, **kwargs: Any) -> None:
        if (graph.signature.batch_size, graph.signature.beam_width) == fallback:
            raise BeamDecodeCaptureUnsupported("Simulated unsupported Decode shape")
        capture(graph, *args, **kwargs)
        _remember_graph(graphs, graph)

    def capture_startup(*args: Any, **kwargs: Any) -> bool:
        if kwargs.get("profile_only"):
            return startup(*args, **kwargs)
        with patch.object(BeamDecodeGraph, "capture", record):
            return startup(*args, **kwargs)

    with patch.object(resources, "capture_multibatch_forward", capture_startup):
        yield graphs


@contextmanager
def check_decode_replay(
    size: int,
    widths: int | tuple[int, ...],
    budget: int,
    graphs: DecodeGraphs | None,
    *,
    capture_step: int | None = None,
) -> Iterator[list[torch.Tensor]]:
    """Check each native replay against the previous stage's retained width."""
    import torch

    from vllm_gr.v1.worker.cuda.beam_decode_graph import (
        BeamDecodeGraph,
        BeamDecodeGraphSignature,
    )
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    schedule = (widths,) * budget if isinstance(widths, int) else widths
    assert len(schedule) == budget
    prefill = CudaStageHooksV2.prefill_logits
    decode = CudaStageHooksV2.decode_logits
    capture = BeamDecodeGraph.capture
    replay = torch.cuda.CUDAGraph.replay
    logits: list[torch.Tensor] = []

    def observe_prefill(*args: Any, **kwargs: Any) -> torch.Tensor:
        result = prefill(*args, **kwargs)
        assert not logits and result.shape[0] == size
        logits.append(result.detach().clone())
        return result

    def online_capture(graph: Any, *args: Any, **kwargs: Any) -> None:
        assert len(logits) - 1 == capture_step and graphs is not None, "Unexpected Decode capture"
        capture(graph, *args, **kwargs)
        _remember_graph(graphs, graph)

    def observe_decode(hooks: Any, owner: Any) -> torch.Tensor:
        step = len(logits) - 1
        width = schedule[step]
        metadata = owner.prepared.metadata
        assert metadata.decode_step == step
        assert metadata.is_last_stage == (step == budget - 2)
        launches: list[Any] = []

        def launch(native: Any) -> None:
            replay(native)
            launches.append(native)

        with patch.object(torch.cuda.CUDAGraph, "replay", launch):
            result = decode(hooks, owner)
        expected = graphs.get((size, width, 0)) if graphs is not None else None
        if expected is None:
            assert not launches and step != capture_step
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
        patch.object(BeamDecodeGraph, "capture", online_capture),
        patch.object(CudaStageHooksV2, "prefill_logits", observe_prefill),
        patch.object(CudaStageHooksV2, "decode_logits", observe_decode),
    ):
        yield logits
    assert len(logits) == budget
