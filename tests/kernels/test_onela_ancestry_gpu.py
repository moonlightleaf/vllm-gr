# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fixed-width Beam links to OneLA Decode history."""

import pytest
import torch

from vllm_gr.ops.cuda.onela_ancestry import resolve_onela_parents

pytestmark = [
    pytest.mark.l2,
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.mark.parametrize("width", [1, 20, 128, 512])  # type: ignore[misc]
@pytest.mark.parametrize("slots", [0, 1, 6])  # type: ignore[misc]
def test_resolve_onela_parents(width: int, slots: int) -> None:
    # Compare the backwards traversal against forward, materialized branches.
    parents = torch.full((1, slots + 2, width), -1, dtype=torch.int32)
    written = torch.empty((slots, width), device="cuda", dtype=torch.bool)
    paths = torch.empty((1, width, slots), device="cuda", dtype=torch.int32)
    error = torch.zeros(1, device="cuda", dtype=torch.int32)
    expected: list[list[int]] = [[] for _ in range(width)]
    for step in range(slots + 1):
        active = torch.ones((1, width), device="cuda", dtype=torch.bool)
        if step:
            rows = [(width - 1 - i // 2 + step) % width for i in range(width)]
            parents[0, step] = torch.tensor(rows)
            expected = [expected[row] + [row] for row in rows]
        result = resolve_onela_parents(parents.cuda(), active, written, paths, error, step, 6)
        assert result.tolist() == [expected]
        assert active.all() and not error.item()
    assert written.all()


@pytest.mark.parametrize("bad", [-1, 1, 3])  # type: ignore[misc]
def test_unwritten_or_out_of_range_parent(bad: int) -> None:
    # Row 1 was inactive. Row 2 has an invalid link but is itself inactive.
    parents = torch.tensor([[[-1] * 3, [bad, 0, 99], [-1] * 3]], device="cuda", dtype=torch.int32)
    written = torch.tensor([[True, False, True]], device="cuda")
    active = torch.tensor([[True, True, False]], device="cuda")
    paths = torch.empty((1, 3, 1), device="cuda", dtype=torch.int32)
    error = torch.zeros(1, device="cuda", dtype=torch.int32)
    result = resolve_onela_parents(parents, active, written, paths, error, 1, 6)
    assert result.tolist() == [[[-1], [0], [-1]]]
    assert active.tolist() == [[False, True, False]]
    assert error.item() == 6
