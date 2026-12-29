# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare startup-captured OneLA forwards with eager forwards on the same engine."""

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


def _check_replay(
    model_env: str,
    *,
    budgets: tuple[int, ...] = (8, 2, 6, 1, 7, 3, 8, 5, 4),
    fallback_size: int | None = None,
) -> None:
    import torch

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.worker.cuda.v2 import gpu_beam_stage_runner_v2 as runner

    width = 4
    prompts = [
        {"prompt_token_ids": list(range(start, start + length))}
        for start, length in ((1000, 577), (2000, 2), (3000, 128), (4000, 31))
    ]
    args = _engine_args(model_env)
    args.update(
        enforce_eager=False,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        max_num_seqs=len(prompts),
    )
    sizes = [1, 2, 3, 4]
    with (
        record_decode_graphs(fallback_size) as graphs,
        GRLLM(
            **args,
            attention_config={"backend": "CUSTOM"},
            gr=dict(
                constraint_mode="none",
                beam_width=[width],
                candidate_width=[width],
                beam_batch_sizes=sizes,
                max_decode_steps=max(budgets),
                prefix_policy="off",
                prefill_graph_enabled=False,
                beam_graph_enabled=True,
                worker_decision=True,
                dense_prefill="off",
            ),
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


@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_env", "scenario"),
    [
        ("VLLM_GR_QWEN35_MODEL", "replay"),
        ("VLLM_GR_QWEN35_MOE_MODEL", "replay"),
        ("VLLM_GR_QWEN35_MODEL", "zero_history_fallback"),
    ],
)
@pytest.mark.timeout(900)  # type: ignore[misc]
def test_qwen35_hybrid_decode_graph(model_env: str, scenario: str) -> None:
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
    elif sys.argv[2] == "zero_history_fallback":
        # The two-token deployment has no history storage, even at capture.
        _check_replay(sys.argv[1], budgets=(2, 1, 2), fallback_size=2)
    else:
        raise ValueError(f"Unknown scenario: {sys.argv[2]}")
