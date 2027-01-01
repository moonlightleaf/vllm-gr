# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise real CUDA selection, control/D2H, width changes and graph replay."""

import gc
from dataclasses import replace

import msgspec
import pytest
import torch

from tests.helpers.gr_config import update_worker_config
from tests.kernels.beam_stage_test_utils import (
    admission_worker,
    dispatch,
    install_decode_model,
    metadata,
    v2_prefill_state,
)
from vllm_gr.config import ConstraintConfig, GRConfig
from vllm_gr.constraints.versioned_table import VersionedConstraintTable
from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import get_stage_runner
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize("per_parent_beam_widths", [(4, 8, 1), (4, 4, 8)])
def test_admission_rejects_later_candidate_width_beyond_backend_capacity(per_parent_beam_widths):
    worker = admission_worker()
    m = metadata()
    m = replace(
        m,
        beam_params=msgspec.structs.replace(
            m.beam_params, per_parent_beam_widths=per_parent_beam_widths
        ),
    )
    with pytest.raises(ValueError, match="constraint backend capacity"):
        get_stage_runner(worker, dispatch(m), hooks_type=CudaStageHooksV2)
    assert not hasattr(worker, "_beam_context")
    assert not hasattr(worker, "_gr_gpu_stage_runner")
    worker._beam_postprocess_workspaces.require.assert_not_called()


@pytest.mark.l2
@pytest.mark.gpu_test
def test_dynamic_candidates_reuse_workspace_across_k_changes():
    from tests.kernels.beam_stage_test_utils import runtime
    from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import GPUDynamicBeam

    owner = runtime(candidate_width=2)
    dynamic = GPUDynamicBeam(owner)
    workspace = (owner.tokens, owner.scores, owner.valid)
    overflow = None
    for rows, k in ((4, 2), (4, 3), (4, 4), (2, 3), (4, 3), (4, 4)):
        dynamic.reset()
        candidates = dynamic.candidate_buffers(rows, k)
        for tensor, base in zip(candidates, workspace, strict=True):
            assert tensor.shape == (rows, k) and tensor.is_contiguous()
            assert tensor.dtype == base.dtype
        if rows * k <= owner.tokens.numel():
            assert all(t.data_ptr() == b.data_ptr() for t, b in zip(candidates, workspace))
        elif overflow is None or rows * k > overflow[0].numel():
            overflow = candidates
        else:
            assert all(t.data_ptr() == b.data_ptr() for t, b in zip(candidates, overflow))


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.parametrize("count", [0, 2])
def test_dynamic_rejects_nonuniform_groups_before_allocating(count):
    from tests.kernels.beam_stage_test_utils import runtime
    from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import GPUDynamicBeam

    owner = runtime()
    owner.dynamic = GPUDynamicBeam(owner)
    owner.worker.kv_cache_config.kv_cache_groups *= count
    with pytest.raises(RuntimeError, match="one uniform KV cache group"):
        owner.prepare_cpu(metadata(1), 0)
    assert not owner.dynamic.buffers


@torch.inference_mode()
@pytest.mark.parametrize("constrained", [True, False])
@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize(
    "widths,per_parent_beam_widths",
    [
        ((4, 2, 1), None),
        ((1, 3, 4), None),
        ((3, 3, 2), None),
        ((2,), None),
        ((3, 2), None),
        ((4, 4, 4), None),
        ((2, 4, 4), (2, 2, 1)),
    ],
)
def test_dynamic_stage_execution_and_reuse(
    widths, per_parent_beam_widths, graph, batch, constrained
):
    # Earlier parameterizations leave worker/graph reference cycles behind.
    # If cyclic GC destroys one of those CUDAGraphs while this test's stream is
    # capturing, the capture is invalidated with cudaErrorStreamCaptureInvalidated.
    # Drain them deterministically before any capture starts.
    gc.collect()
    worker = admission_worker()
    from tests.constraints.test_table import make_table
    from vllm_gr.constraints.loader import _upload_cuda_backend

    backend, _ = _upload_cuda_backend(
        make_table(),
        device=worker.device,
        max_top_k=2 if per_parent_beam_widths is not None else 4,
        max_rows=batch * 4,
    )
    backend.mark_ready()
    worker.constraint_backend = VersionedConstraintTable(backend, loader=lambda _: backend)
    if not constrained:
        worker.constraint_backend = None
        update_worker_config(worker, constraint=ConstraintConfig())
    worker.model_config.enforce_eager = not graph
    worker.model_config.max_model_len = 64
    update_worker_config(worker, beam_graph_enabled=graph)
    base = torch.tensor([0.1, 0.7, -0.3, 0.2, 0.5, -0.9], device="cuda", dtype=torch.float16)
    weights = torch.arange(6, device="cuda", dtype=torch.float16) * 0.031
    install_decode_model(worker, lambda ids, positions: base + ids[:, None] * weights)
    if graph and per_parent_beam_widths is None and all(width == 4 for width in widths):
        # V2 publishes fixed-width Decode graphs only through startup capture.
        from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
            capture_multibatch_forward,
        )

        # Startup capture must fit the backend capacity: the default set
        # (1, 2, 4) exceeds max_rows = batch * 4. Capture only this B.
        update_worker_config(
            worker,
            deployment=replace(
                GRConfig.from_vllm_config(worker.vllm_config).deployment,
                beam_batch_sizes=(batch,),
            ),
        )
        update_worker_config(worker, beam_worker_decision=True)
        assert capture_multibatch_forward(worker, allow_eager_fallback=False)
    legal = {(): [1, 3], (1,): [2, 4], (3,): [5], (1, 2): [0, 1], (1, 4): [3], (3, 5): [1, 4]}
    storage: dict[int, object] = {}
    first_owner = None
    for repeat in range(2):
        expected: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
        for stage, width in enumerate(widths):
            m = metadata(stage, n=len(widths))
            m = replace(
                m,
                kv_blocks=tuple((i + 1,) for i in range(batch)),
                request_ids=tuple(
                    "session-0" if i == 0 else f"session-0:{i}" for i in range(batch)
                ),
                num_prompt_tokens=sum(7 + i for i in range(batch)),
                num_prompt_tokens_by_request=tuple(7 + i for i in range(batch)),
                beam_params=msgspec.structs.replace(
                    m.beam_params,
                    dynamic_beam_widths=widths,
                    per_parent_beam_widths=per_parent_beam_widths,
                ),
                output_options=msgspec.structs.replace(
                    m.output_options, num_return_sequences=min(2, widths[-1])
                ),
            )
            scheduled = dispatch(m)
            scheduled.num_scheduled_tokens = {
                req: (7 + i if stage == 0 else 1) for i, req in enumerate(m.request_ids)
            }
            owner = get_stage_runner(worker, scheduled, hooks_type=CudaStageHooksV2)
            assert (owner.dynamic is not None) == (
                per_parent_beam_widths is not None or any(width != 4 for width in widths)
            )
            if first_owner is None:
                first_owner = owner
            assert owner is first_owner

            def prefill(w, scheduled):
                w.execute_model_state = v2_prefill_state(
                    scheduled, base[None, :].expand(batch, -1).contiguous()
                )

            owner.execute(scheduled, prefill)
            assert owner.logits.shape[0] == batch * (1 if stage == 0 else widths[stage - 1])
            if stage and owner.dynamic is not None:
                active_width = widths[stage - 1]
                assert owner.inputs.block_size == 16
                assert owner.inputs.max_blocks == 4
                assert owner.inputs is storage.setdefault(active_width, owner.inputs)
                assert owner.input_ids.numel() == batch * active_width
            if stage and graph:
                assert owner.graph.ready
                assert owner.graph.signature.beam_width == widths[stage - 1]
            # Scalar enumeration uses full-vocabulary CUDA score semantics,
            # independently of the production Beam state and selection helper.
            choices = []
            for prefix, score in expected:
                ids = torch.tensor([prefix[-1] if prefix else 0], device="cuda")
                logits = base if not prefix else base + ids[:, None] * weights
                logprobs = logits.float().reshape(-1).log_softmax(0).cpu().tolist()
                parent_choices = []
                for token in legal.get(prefix, []) if constrained else range(6):
                    total = float(torch.tensor(score, dtype=torch.float32) + logprobs[token])
                    parent_choices.append((prefix + (token,), total))
                top_k = width if per_parent_beam_widths is None else per_parent_beam_widths[stage]
                choices.extend(sorted(parent_choices, key=lambda item: -item[1])[:top_k])
            expected = sorted(choices, key=lambda item: -item[1])[:width]
            receipt = owner.sample()
            result = getattr(receipt.get_output(), GR_WORKER_RESULT_ATTR)[m.session_id]
        assert result.resources_released and owner.closed
        assert result.terminal_result.failure is None
        assert len(result.terminal_result.output.items) == batch
        for item in result.terminal_result.output.items:
            assert [s.token_ids for s in item.sequences] == [s[0] for s in expected[:2]]
        actual = result.terminal_result.output.items[0].sequences
        assert [s.token_ids for s in actual] == [s[0] for s in expected[:2]]
        assert [s.cumulative_logprob for s in actual] == pytest.approx(
            [s[1] for s in expected[:2]], abs=2e-6
        )
        assert not worker._beam_sessions
        assert owner.beam.session.context.registry.num_active_sessions == 0


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.parametrize("publish_parents", [False, True])
@torch.inference_mode()
def test_dynamic_parent_publication_follows_rebound_state(publish_parents):
    from vllm_gr.ops.cuda.onela_ancestry import resolve_onela_parents
    from vllm_gr.v1.beam.dynamic_width import get_stage_pools
    from vllm_gr.v1.worker.cuda.gr_inputs import ERROR_DISPATCH_STATE

    worker = admission_worker(max_rows=8)

    def run(stop_token_ids):
        m = metadata()
        m = replace(
            m,
            request_ids=(m.session_id, "session-0:1"),
            num_prompt_tokens=14,
            num_prompt_tokens_by_request=(7, 7),
            beam_params=msgspec.structs.replace(
                m.beam_params,
                dynamic_beam_widths=(2, 3, 4),
                per_parent_beam_widths=(2, 2, 2),
                stop_token_ids=stop_token_ids,
                ignore_stop_tokens=True,
            ),
        )
        scheduled = dispatch(m)
        scheduled.num_scheduled_tokens = dict.fromkeys(m.request_ids, 7)
        owner = get_stage_runner(worker, scheduled, hooks_type=CudaStageHooksV2)
        dynamic = owner.dynamic
        assert dynamic is not None
        state, context = owner.beam.state, owner.beam.session.context
        parents = state.history_parent_ids.fill_(-9)
        expected = parents.clone()
        written = state.active_mask.new_empty(2, 4)
        paths, progress = parents.new_empty(2, 4, 1), parents.new_empty(2)

        def advance(view, ids, scores, last=False):
            tokens = parents.new_tensor(ids)
            local = state.beam_scores.new_tensor(scores)
            candidates = (tokens, local, torch.ones_like(tokens, dtype=torch.bool))
            dynamic.advance(view, candidates, last, publish_parents=publish_parents)
            assert torch.equal(parents, expected)
            if publish_parents and not last:
                active = state.active_mask[:2, : view.output_width].contiguous()
                resolve_onela_parents(
                    parents[:2],
                    active,
                    written,
                    paths,
                    state.error_code[:2],
                    view.stage_index,
                    ERROR_DISPATCH_STATE,
                    progress=progress,
                )
                assert not state.error_code[:2].any()

        prefill = owner.beam.layout
        advance(prefill, [[1, 2], [3, 4]], [[-1, -2], [-1, -3]])
        source = get_stage_pools(context, 2)[0]
        source.unshared_key[:2, :, 0, 0, 0].copy_(state.input_ids[:2, :2])
        source.unshared_value[:2, :, 0, 0, 0].copy_(-state.input_ids[:2, :2])

        # Cumulative scores [-4, -9, -3, -5] and [-3, -5, -4, -7] are grouped
        # by local parent. The second request's flat indices would be [2, 2, 3].
        local_ids = parents.new_tensor([[0, 1, 1], [0, 0, 1]])
        if publish_parents:
            expected[:2, 1, :3] = local_ids
        decode = replace(prefill, kind="decode", stage_index=1, decode_step=0)
        advance(decode, [[1, 2]] * 4, [[-3, -8], [-1, -3], [-2, -4], [-1, -4]])
        target = get_stage_pools(context, 3)[0]
        assert target.unshared_key[:2, :, 0, 0, 0].tolist() == [[1, 2, 2], [3, 3, 4]]
        assert target.unshared_value[:2, :, 0, 0, 0].tolist() == [[-1, -2, -2], [-3, -3, -4]]
        if publish_parents:
            assert torch.equal(paths[:, :3, 0], local_ids)

        last = replace(decode, stage_index=2, decode_step=1)
        advance(last, [[1, 2]] * 6, [[-1, -6]] * 6, last=True)
        done = torch.Event()
        done.record()
        owner.release(owner.binding, consumer_done=done)
        return owner, dynamic, parents

    # Changing the ignored stop IDs rebuilds the Beam state on the same adapter.
    owner, dynamic, retired = run(())
    retired.fill_(-7)
    rebound, reused, current = run((2,))
    assert rebound is owner and reused is dynamic
    assert current.data_ptr() != retired.data_ptr()
    assert retired.eq(-7).all()


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.parametrize("change", ["page", "batch", "length"])
def test_dynamic_capacity_checked_before_rebinding(change):
    from tests.kernels.beam_stage_test_utils import runtime
    from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import GPUDynamicBeam

    owner = runtime()
    dynamic = GPUDynamicBeam(owner)
    dynamic.activate(4, 32)
    original = owner.inputs
    owner.worker.model_config.max_model_len -= 1
    dynamic.activate(4, 32)
    assert owner.inputs is original
    dynamic.activate(2, 32)
    if change == "batch":
        owner.bindings *= 2
    elif change == "length":
        owner.worker.model_config.max_model_len = original.max_model_len + 1
    with pytest.raises(RuntimeError, match="dynamic input capacity"):
        dynamic.activate(4, 16 if change == "page" else 32)
    assert all(getattr(owner, name) is value for name, value in dynamic.buffers[2].items())


def _read_last_prompt_token(views, pages):
    last = views["prefix_lengths"].long() - 1
    block_size = pages.shape[1]
    page = views["blocks"].index_select(0, last // block_size).long()
    return pages[page, last % block_size]


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.parametrize("dynamic", [False, True])
@torch.inference_mode()
def test_decode_graph_replays_last_active_page(dynamic):
    from tests.kernels.beam_stage_test_utils import runtime
    from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import GPUDynamicBeam

    gc.collect()
    owner = runtime()
    if dynamic:
        owner.dynamic = GPUDynamicBeam(owner)
    shared = owner.inputs
    block_size = shared.block_size
    pages = torch.arange(8 * block_size, device="cuda").view(8, block_size)
    graphs = {}
    addresses = set()
    for width in (4, 2, 4) if dynamic else (4,):
        stage = metadata(1)
        if dynamic:
            stage = replace(
                stage,
                beam_params=msgspec.structs.replace(
                    stage.beam_params, dynamic_beam_widths=(width, 2, 4)
                ),
            )
        # The last token moves from the end of block 3 to the start of block 7.
        for slot, prompt in enumerate((2 * block_size, 2 * block_size + 1)):
            entry = replace(
                stage,
                num_prompt_tokens=prompt,
                num_prompt_tokens_by_request=(prompt,),
                kv_blocks=((1, 3, 7),),
            )
            prepared = owner.prepare_cpu(entry, slot)
            assert owner.inputs is shared
            assert owner.input_ids.numel() == width
            views = shared.upload(prepared)
            addresses.add(views["blocks"].data_ptr())
            expected = _read_last_prompt_token(views, pages)
            assert expected.item() == (4 * block_size - 1 if slot == 0 else 7 * block_size)
            if width not in graphs:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = _read_last_prompt_token(views, pages)
                graphs[width] = graph, result
            graph, result = graphs[width]
            graph.replay()
            torch.testing.assert_close(result, expected)
    assert len(addresses) == 1


@pytest.mark.l2
@pytest.mark.gpu_test
@torch.inference_mode()
def test_v2_aligned_block_table_replay():
    from types import SimpleNamespace

    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    from vllm.v1.worker.gpu.block_table import BlockTables

    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16)
    group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
    config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))
    tables = BlockTables(
        block_sizes=[group.block_size],
        max_num_reqs=1,
        max_num_batched_tokens=129,
        max_num_blocks_per_group=[group.block_table_width(config, 129)],
        device=torch.device("cuda"),
    )
    (capture_table,) = tables.get_dummy_block_tables(1)
    assert capture_table.shape == (1, 16)
    address = capture_table.data_ptr()
    index = torch.zeros(1, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        last_page = capture_table[0, 8].clone()

    # The native runner gathers rows outside the captured model forward.
    for page in (17, 23, 17):
        tables.append_block_ids(0, ([*range(1, 9), page],), overwrite=True)
        tables.apply_staged_writes()
        (table,) = tables.gather_block_tables(index, 1)
        assert table.shape == (1, 16)
        assert table.data_ptr() == address
        graph.replay()
        assert last_page.item() == page
