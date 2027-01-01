# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Request-local Beam links to OneLA Decode history."""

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


def test_dynamic_parents_reuse_capacity_without_stale_links() -> None:
    batch, capacity, depth = 2, 20, 6
    parents = torch.full((batch, 3, capacity), -1, device="cuda", dtype=torch.int32)
    written = torch.zeros(depth * batch, capacity, device="cuda", dtype=torch.bool)
    paths = parents.new_full((batch, capacity, depth), -1)
    progress, error = parents.new_empty(2), parents.new_zeros(batch)
    mask = written.new_ones(batch * capacity)

    def resolve(step: int, width: int) -> torch.Tensor:
        active = mask[: batch * width].view(batch, width)
        resolve_onela_parents(parents, active, written, paths, error, step, 6, progress=progress)
        assert progress.tolist() == [step, 1]
        return active

    # Shrink from 20 to 8. The second prompt can still use its parent 17.
    resolve(0, capacity)
    parents[0, 1, :8] = 3
    parents[1, 1, :8] = 17
    assert resolve(1, 8).all()
    assert paths[:, :8, 0].tolist() == [[3] * 8, [17] * 8]
    assert not error.any()

    # Reuse the same storage for 4 -> 16. Inactive and stale rows must disappear.
    mask[1:4:2] = False
    resolve(0, 4)
    assert written[0].tolist() == [True, False, True, False] + [False] * 16
    assert written[1].tolist() == [True] * 4 + [False] * 16
    parents[:, 1, :16] = 2
    parents[0, 1, :3] = parents.new_tensor([1, 12, capacity])
    parents[1, 1, 0] = -1
    mask.fill_(True)
    mask[16] = False  # Invalid parent on an inactive lane is harmless.
    active = resolve(1, 16)
    assert active.tolist() == [[False] * 3 + [True] * 13, [False] + [True] * 15]
    assert paths[:, :16, 0].tolist() == [[-1] * 3 + [2] * 13, [-1] + [2] * 15]
    assert error.tolist() == [6, 0]
    assert not written[batch:].any()


def test_reject_invalid_active_width_or_layout() -> None:
    paths = torch.empty(2, 4, 0, device="cuda", dtype=torch.int32)
    parents, error, progress = paths.new_empty(2, 2, 4), paths.new_zeros(2), paths.new_empty(2)
    mask = torch.ones(2, 5, device="cuda", dtype=torch.bool)
    written = mask.new_empty(0, 4)
    for bad in (mask[:, :0], mask, mask.flatten(), mask[:1, :3], mask[:, :3]):
        with pytest.raises(ValueError, match="OneLA"):
            resolve_onela_parents(parents, bad, written, paths, error, 0, 6, progress=progress)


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
