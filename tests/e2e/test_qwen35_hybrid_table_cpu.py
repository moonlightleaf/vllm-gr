# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the Qwen3.5 table reference without a model or GPU."""

import math

import pytest
import torch

from tests.e2e.test_qwen35_hybrid_table_gpu import _table_reference

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_table_reference_ranks_raw_logits_before_normalization() -> None:
    prefill = torch.zeros(1, 20)
    prefill[0, 4] = 2**-25
    # Token 19 wins even though the normalized FP32 scores all round to the same value.
    assert prefill.log_softmax(-1).unique().numel() == 1
    second = torch.full((4, 20), -100.0)
    second[:, 0] = 0
    final = torch.full_like(second, -100.0)
    final[:, 4] = 0

    beams = _table_reference([prefill, second, final], widths=(4,) * 3, candidates=(4,) * 3)
    assert [path[0] for path, _ in beams] == [19, 15, 16, 17]


def test_table_reference_breaks_fp32_score_ties_by_parent_then_candidate_rank() -> None:
    prefill = torch.zeros(1, 20)
    second = torch.full((2, 20), -100.0)
    second[:, 0] = -32
    second[:, -1] = 0  # Illegal token 34 makes both surviving prefixes score below -32.
    final = torch.zeros(2, 20)
    final[0, 5] = 2**-21
    final[1, 4] = 2**-20
    # Parent 1's advantage disappears in the FP32 sum. Parent 0 ranks token 20 first.
    local = final.log_softmax(-1)
    assert local[1, 4] > local[0, 5] > local[0, 4]

    beams = _table_reference([prefill, second, final], widths=(2,) * 3, candidates=(2,) * 3)
    assert [path for path, _ in beams] == [(15, 15, 20), (15, 15, 19)]
    assert beams[0][1] == beams[1][1]


def test_table_reference_groups_interleaved_parents_before_final_step() -> None:
    # Prefill ranks tokens [18, 16, 15, 17]. The next Top-4 has parents [1, 2, 3, 2].
    prefill = torch.zeros(1, 20)
    prefill[0, :4] = torch.tensor([0.24, 0.26, 0.23, 0.27])
    second = torch.zeros(4, 20)
    second[:, :4] = torch.diag(torch.tensor([0.10, 0.80, 0.55, 0.50]))
    second[2, 0] = 0.40

    # Final rows consume parents [1, 2, 2, 3], each with a distinct winning token.
    final = torch.zeros(4, 20)
    final[:, 4:8] = torch.diag(torch.tensor([0.25, 0.90, 0.70, 0.80]))
    for probs in (second, final):
        # Token 34 contributes to normalization but is illegal at both Decode steps.
        probs[:, -1] = 1 - probs.sum(dim=1)

    beams = _table_reference(
        [prefill.log(), second.log(), final.log()], widths=(4,) * 3, candidates=(4,) * 3
    )
    assert [path for path, _ in beams] == [
        (15, 17, 20),
        (17, 18, 22),
        (15, 15, 21),
        (16, 16, 19),
    ]
    assert [score for _, score in beams] == pytest.approx(
        [
            math.log(0.24 * 0.55 * 0.90),
            math.log(0.23 * 0.50 * 0.80),
            math.log(0.24 * 0.40 * 0.70),
            math.log(0.26 * 0.80 * 0.25),
        ],
        abs=1e-5,
    )


def test_table_reference_limits_candidates_before_ranking_parents() -> None:
    prefill = torch.full((1, 20), -30.0)
    prefill[0, :2] = torch.tensor([1.0, 0.0])
    second = torch.full((2, 20), -30.0)
    second[:, :2] = torch.tensor([[0.1, 0.0], [0.0, -3.0]])
    final = torch.full_like(second, -30.0)
    final[:, 4:6] = torch.tensor([[1.0, 0.0], [0.9, 0.0]])

    # With K=2 the second child of token 15 outranks the best child of 16.
    logits = [prefill, second, final]
    one = _table_reference(logits, widths=(2, 2, 4), candidates=(2, 1, 2))
    two = _table_reference(logits, widths=(2, 2, 4), candidates=(2, 2, 2))
    assert [path for path, _ in one] == [(15, 15, 19), (16, 15, 19), (15, 15, 20), (16, 15, 20)]
    assert [path for path, _ in two] == [(15, 15, 19), (15, 16, 19), (15, 15, 20), (15, 16, 20)]
