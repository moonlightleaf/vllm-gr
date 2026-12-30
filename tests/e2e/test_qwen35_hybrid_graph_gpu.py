# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare startup-captured hybrid Beam forwards with eager execution."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import _engine_args
from tests.helpers.beam_decode_replay import check_decode_replay, record_decode_graphs

if TYPE_CHECKING:
    import torch

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


def _graph_engine(
    model_env: str,
    width: int,
    sizes: list[int],
    steps: int,
    mode: str = "NONE",
    *,
    decode_graph_widths: list[int] | None = None,
) -> Any:
    from vllm_gr.entrypoints.gr import GRLLM

    args = _engine_args(model_env)
    args.update(
        enforce_eager=False,
        compilation_config={"mode": 0, "cudagraph_mode": mode},
        max_num_seqs=max(sizes),
    )
    if mode != "NONE":
        # Bucket 256 fits two prompts but exceeds a single request's context.
        # This exercises same-bucket PIECEWISE fallback without hiding a graph.
        args.update(max_model_len=192, max_num_batched_tokens=384)
    return GRLLM(
        **args,
        attention_config={"backend": "CUSTOM"},
        gr=dict(
            constraint_mode="none",
            beam_width=[width],
            candidate_width=[width],
            beam_batch_sizes=sizes,
            max_decode_steps=steps,
            prefix_policy="off",
            prefill_graph_enabled=mode != "NONE",
            prefill_token_buckets=[1, 2, 128, 256],
            beam_graph_enabled=True,
            decode_graph_widths=decode_graph_widths,
            worker_decision=True,
            dense_prefill="off",
        ),
    )


def _check_replay(
    model_env: str,
    *,
    budgets: tuple[int, ...] = (8, 2, 6, 1, 7, 3, 8, 5, 4),
    fallback_size: int | None = None,
    decode_graph_widths: list[int] | None = None,
) -> None:
    import torch

    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.worker.cuda.v2 import gpu_beam_stage_runner_v2 as runner

    width = 4
    prompts = [
        {"prompt_token_ids": list(range(start, start + length))}
        for start, length in ((1000, 577), (2000, 2), (3000, 128), (4000, 31))
    ]
    sizes = [1, 2, 3, 4]
    with (
        record_decode_graphs(fallback_size) as graphs,
        _graph_engine(
            model_env, width, sizes, max(budgets), decode_graph_widths=decode_graph_widths
        ) as llm,
    ):
        ready = llm.llm_engine.collective_rpc("get_gr_worker_readiness")[0]["graph"]
        captured = {size for size in sizes if size != fallback_size}
        assert set(graphs) == captured
        assert len({id(graph) for graph in graphs.values()}) == len(graphs)
        assert {tuple(key) for key in ready["captured"]} == {(b, width, 0) for b in captured}
        assert ready["fallback"] == (
            {} if fallback_size is None else {str(fallback_size): "capture_unsupported"}
        )

        def search(
            size: int, budget: int, expected_graph: torch.cuda.CUDAGraph | None
        ) -> tuple[Any, list[torch.Tensor]]:
            params = BeamSearchParams(
                beam_width=width, max_tokens=budget, temperature=1.0, ignore_eos=True
            )
            with check_decode_replay(size, width, budget, expected_graph) as logits:
                rows = llm.beam_search(prompts[:size], params, output_mode="full", use_tqdm=False)
            assert len(rows) == size and all(len(row.sequences) == width for row in rows)
            outputs = [
                [(s.tokens, s.cum_logprob, s.finish_reason, s.stop_reason) for s in row.sequences]
                for row in rows
            ]
            return outputs, logits

        # Repeat the longest budget with different inputs after reusing every slot.
        for budget in budgets:
            prompts = prompts[1:] + prompts[:1]
            for size in (4, 1, 3, 2):
                actual, observed = search(size, budget, graphs.get(size))
                # Only bypass replay. Keep the same Prefill, LM head and selection.
                with patch.object(runner, "should_replay_decode_graph_v2", return_value=False):
                    expected, reference = search(size, budget, None)
                assert actual == expected, (size, budget)
                for step, (x, y) in enumerate(zip(observed, reference, strict=True)):
                    assert x.dtype == y.dtype and torch.equal(
                        x.view(torch.uint8), y.view(torch.uint8)
                    ), (size, budget, step)


def _check_prefill_replay(model_env: str, mode: str, *, steps: int = 3) -> None:
    """Vary boundaries on the same graph, with an equally padded eager control."""
    import torch
    from vllm import envs
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode as Mode
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Desc

    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    width = 4
    with (
        record_decode_graphs() as decode,
        _graph_engine(model_env, width, [1, 2], steps, mode) as llm,
    ):
        worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
        runner = worker.model_runner
        manager = runner.cudagraph_manager
        mapping = runner._gr_beam_kv_cache_mapping
        layers = runner.compilation_config.static_forward_context
        # The test checkpoints have four-tap BF16 convolution and 128-dim
        # heads. Check the native backend independently of GR admission.
        gdn = [e for e in mapping.layers if e.kv_cache_group_id != mapping.full_attention_group_id]
        full = (
            mode in ("FULL", "FULL_AND_PIECEWISE")
            and not envs.VLLM_BATCH_INVARIANT
            and hasattr(torch.ops._C, "gdn_prefill_conv")
            and all(layers[e.layer_name].gdn_prefill_backend == "flashinfer" for e in gdn)
        )
        assert not manager.full_capture_failures
        full_shapes = {(1, 1), (1, 2), (2, 2), (1, 128), (2, 128), (2, 256)} if full else set()
        assert set(manager.graphs) == {Desc(Mode.FULL, c, b) for b, c in full_shapes}
        assert set(decode) == ({1, 2} if steps > 1 else set())
        wrapper = manager.breakable_cg_runner
        entries = wrapper.entries if wrapper is not None else {}
        captures = {key.num_tokens: entry.capture for key, entry in entries.items()}
        assert set(captures) == (set() if mode == "FULL" else {1, 2, 128, 256})
        assert all(c.num_graphs > 0 and c.num_eager_breaks > 0 for c in captures.values())
        launches: list[Any] = []
        state: list[torch.Tensor] = []
        prefill = CudaStageHooksV2.prefill_logits

        def record(hooks: Any, original: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
            result = prefill(hooks, original, output, *args, **kwargs)
            for layer in gdn:
                group = layer.kv_cache_group_id
                cache = layers[layer.layer_name].kv_cache
                slots: set[int] = set()
                for req in output.scheduled_new_reqs:
                    (slot,) = req.block_ids[group]
                    assert slot > 0 and slot not in slots
                    slots.add(slot)
                    state.extend(x[slot].clone() for x in cache)
            return result

        def track(replay: Any) -> Any:
            def launch(graph: Any) -> None:
                replay(graph)
                if graph in manager.graphs.values() or graph in captures.values():
                    launches.append(graph)

            return launch

        def run(lengths: tuple[int, ...], budget: int) -> tuple[Any, list[torch.Tensor]]:
            prompts = [
                {"prompt_token_ids": list(range(1000 * row, 1000 * row + length))}
                for row, length in enumerate(lengths, start=1)
            ]
            params = BeamSearchParams(
                beam_width=width, max_tokens=budget, temperature=1.0, ignore_eos=True
            )
            launches.clear()
            state.clear()
            with (
                patch.object(CudaStageHooksV2, "prefill_logits", record),
                patch.object(
                    torch.cuda.CUDAGraph,
                    "capture_begin",
                    side_effect=AssertionError("online capture"),
                ),
                check_decode_replay(
                    len(lengths), width, budget, decode.get(len(lengths))
                ) as logits,
                patch.object(torch.cuda.CUDAGraph, "replay", track(torch.cuda.CUDAGraph.replay)),
                patch.object(
                    BreakableCUDAGraphCapture, "replay", track(BreakableCUDAGraphCapture.replay)
                ),
            ):
                rows = llm.beam_search(prompts, params, output_mode="full", use_tqdm=False)
            assert state and len(rows) == len(prompts)
            assert torch.stack([torch.isfinite(x).all() for x in state]).all()
            return [[(s.tokens, s.cum_logprob) for s in r.sequences] for r in rows], logits + state

        # Observe dispatch as well as the replay objects. A miss must use
        # the original length, including a FULL-only miss within the grid.
        dispatch = manager.dispatch
        descriptors: list[Desc] = []

        def observe_dispatch(*args: Any, **kwargs: Any) -> Any:
            desc = dispatch(*args, **kwargs)
            descriptors.append(desc)
            return desc

        # Keep controls out of the replay sequence. In combined mode the
        # final three batches switch FULL -> PIECEWISE -> FULL at bucket 256.
        observed_batches = []
        for lengths, budget, bucket in (
            ((1,), 1, 1),
            ((1, 1), steps, 2),
            ((127, 1), steps, 128),
            ((63, 64), 1, 128),
            ((1, 126), steps, 128),
            ((128,), steps, 128),
            ((128, 129), 1, None),
            ((1, 127), steps, 128),
            ((128, 128), steps, 256),
            ((129,), steps, 256),
            ((127, 129), steps, 256),
        ):
            batch, tokens = len(lengths), sum(lengths)
            expected = Desc(Mode.NONE, tokens, batch)
            graphs = []
            if bucket is not None:
                if (batch, bucket) in full_shapes and (
                    tokens == bucket or not current_platform.is_device_capability(90)
                ):
                    expected = Desc(Mode.FULL, bucket, batch)
                    graphs = [manager.graphs[expected]]
                elif bucket in captures:
                    expected = Desc(Mode.PIECEWISE, bucket, None)
                    graphs = [captures[bucket]]
            descriptors.clear()
            with patch.object(manager, "dispatch", observe_dispatch):
                actual, observed = run(lengths, budget)
            assert descriptors == [expected], lengths
            assert launches == graphs, lengths
            control = Desc(Mode.NONE, expected.num_tokens, batch)
            observed_batches.append((lengths, budget, control, actual, observed))

        for lengths, budget, control, actual, observed in observed_batches:
            with patch.object(manager, "dispatch", return_value=control):
                reference, eager = run(lengths, budget)
            assert not launches and actual == reference, lengths
            for x, y in zip(observed, eager, strict=True):
                assert torch.equal(
                    x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
                ), lengths
        assert len(entries) == len(captures)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_env", "scenario"),
    [
        ("VLLM_GR_QWEN35_MODEL", "replay"),
        ("VLLM_GR_QWEN35_MODEL", "extra_widths"),
        ("VLLM_GR_QWEN35_MODEL", "FULL_AND_PIECEWISE"),
        ("VLLM_GR_QWEN35_MODEL", "FULL"),
        ("VLLM_GR_QWEN35_MODEL", "PIECEWISE"),
        ("VLLM_GR_QWEN35_MODEL", "prefill_only"),
        ("VLLM_GR_QWEN35_MOE_MODEL", "replay"),
        ("VLLM_GR_QWEN35_MOE_MODEL", "FULL_AND_PIECEWISE"),
        ("VLLM_GR_QWEN35_MODEL", "zero_history_fallback"),
    ],
)
@pytest.mark.timeout(900)  # type: ignore[misc]
def test_qwen35_hybrid_graph(model_env: str, scenario: str) -> None:
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    subprocess.run(
        [sys.executable, "-m", "tests.e2e.test_qwen35_hybrid_graph_gpu", model_env, scenario],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
        timeout=840,
    )


if __name__ == "__main__":
    if sys.argv[2] == "replay":
        _check_replay(sys.argv[1])
    elif sys.argv[2] in ("FULL_AND_PIECEWISE", "FULL", "PIECEWISE", "prefill_only"):
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
        if sys.argv[2] == "prefill_only":
            _check_prefill_replay(sys.argv[1], "FULL_AND_PIECEWISE", steps=1)
        else:
            _check_prefill_replay(sys.argv[1], sys.argv[2])
    elif sys.argv[2] == "extra_widths":
        # A shared deployment config may request widths for dynamic Beam.
        # Hybrid startup must still publish only the fixed-width graphs.
        _check_replay(sys.argv[1], budgets=(3,), decode_graph_widths=[2])
    elif sys.argv[2] == "zero_history_fallback":
        # The two-token deployment has no history storage, even at capture.
        _check_replay(sys.argv[1], budgets=(2, 1, 2), fallback_size=2)
    else:
        raise ValueError(f"Unknown scenario: {sys.argv[2]}")
