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
    progress = torch.empty(2, device="cuda", dtype=torch.int32)
    error = torch.zeros(1, device="cuda", dtype=torch.int32)
    expected: list[list[int]] = [[] for _ in range(width)]
    for step in range(slots + 1):
        active = torch.ones((1, width), device="cuda", dtype=torch.bool)
        if step:
            rows = [(width - 1 - i // 2 + step) % width for i in range(width)]
            parents[0, step] = torch.tensor(rows)
            expected = [expected[row] + [row] for row in rows]
        resolve_onela_parents(
            parents.cuda(), active, written, paths, error, step, 6, progress=progress
        )
        assert paths[:, :, :step].tolist() == [expected]
        assert active.all() and not error.item()
    assert written.all()


@pytest.mark.parametrize("bad", [-1, 1, 3])  # type: ignore[misc]
def test_unwritten_or_out_of_range_parent(bad: int) -> None:
    # Row 1 was inactive. Row 2 has an invalid link but is itself inactive.
    parents = torch.tensor([[[-1] * 3, [bad, 0, 99], [-1] * 3]], device="cuda", dtype=torch.int32)
    written = torch.tensor([[True, False, True]], device="cuda")
    active = torch.tensor([[True, True, False]], device="cuda")
    paths = torch.empty((1, 3, 1), device="cuda", dtype=torch.int32)
    progress = torch.empty(2, device="cuda", dtype=torch.int32)
    error = torch.zeros(1, device="cuda", dtype=torch.int32)
    resolve_onela_parents(parents, active, written, paths, error, 1, 6, progress=progress)
    assert paths.tolist() == [[[-1], [0], [-1]]]
    assert active.tolist() == [[False, True, False]]
    assert error.item() == 6


def test_parent_links_and_failures_are_local_to_each_prompt() -> None:
    parents = torch.full((2, 4, 3), -1, device="cuda", dtype=torch.int32)
    written = torch.empty((4, 3), device="cuda", dtype=torch.bool)
    paths = torch.empty((2, 3, 2), device="cuda", dtype=torch.int32)
    progress = torch.empty(2, device="cuda", dtype=torch.int32)
    error = torch.zeros(2, device="cuda", dtype=torch.int32)
    active = torch.tensor([[True, False, True], [True, True, True]], device="cuda")
    resolve_onela_parents(parents, active, written, paths, error, 0, 6, progress=progress)
    parents[:, 1] = torch.tensor([[2, 0, 2], [1, 1, 0]], device="cuda")
    active.fill_(True)
    resolve_onela_parents(parents, active, written, paths, error, 1, 6, progress=progress)
    assert error.tolist() == [0, 0]
    assert written.tolist() == [[True, False, True], [True] * 3, [True] * 3, [True] * 3]
    # Parent 3 would alias the next request if indexed across a flat batch.
    parents[:, 2] = torch.tensor([[3, 1, 0], [1, 2, 2]], device="cuda")
    resolve_onela_parents(parents, active, written, paths, error, 2, 6, progress=progress)
    assert paths.tolist() == [[[-1, -1], [0, 1], [2, 0]], [[1, 1], [0, 2], [0, 2]]]
    assert active.tolist() == [[False, True, True], [True] * 3]
    assert error.tolist() == [6, 0]


@pytest.mark.parametrize("slots", [0, 1, 3, 6])  # type: ignore[misc]
def test_publish_live_depth_without_repacking_paths(slots: int) -> None:
    batch, width, depth = 2, 4, 6
    parents = torch.zeros((batch, slots + 2, width), device="cuda", dtype=torch.int32)
    parents[1].fill_(width - 1)
    written = torch.zeros((depth * batch, width), device="cuda", dtype=torch.bool)
    paths = torch.full((batch, width, depth), -1, device="cuda", dtype=torch.int32)
    error = torch.zeros(batch, device="cuda", dtype=torch.int32)
    active = torch.ones((batch, width), device="cuda", dtype=torch.bool)
    progress = torch.full((2,), -1, device="cuda", dtype=torch.int32)
    for step in range(slots + 1):
        resolve_onela_parents(parents, active, written, paths, error, step, 6, progress=progress)
        assert progress.tolist() == [step, slots]
        assert paths[0, :, :step].eq(0).all()
        assert paths[1, :, :step].eq(width - 1).all()
        assert paths[:, :, step:].eq(-1).all()
    assert written[: batch * slots].all()
    assert not written[batch * slots :].any()
    assert not error.any()
