# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR/native row boundary and independent multi-B capture policy."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2


def test_prefill_restores_member_order_without_reordering_native_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.utils import torch_utils

    # Load native dependencies before replacing the converter. Otherwise their
    # module-level imports can retain this CPU-only double after monkeypatch
    # restores torch_utils, breaking CUDA tests later in the same process.
    import_module("vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2")
    logical = ("a", "b", "c", "d")
    native = ("d", "b", "c", "a")
    batch = SimpleNamespace(
        req_ids=list(native),
        cu_num_logits_np=np.arange(5),
        logits_indices=torch.tensor([0, 2, 5, 9]),
        idx_mapping=torch.tensor([6, 1, 7, 3]),
        query_start_loc=torch.tensor([0, 1, 3, 6, 10]),
    )
    worker = SimpleNamespace(
        device="cpu",
        kv_connector_output=object(),
        model=SimpleNamespace(compute_logits=lambda h: h),
        execute_model_state=SimpleNamespace(
            hidden_states=torch.arange(10)[:, None], input_batch=batch
        ),
        req_states=SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=object())),
        postprocess_num_computed_tokens=Mock(),
    )
    monkeypatch.setattr(
        torch_utils, "async_tensor_h2d", lambda x, dtype, device: torch.tensor(x, dtype=dtype)
    )
    scheduled = SimpleNamespace(gr_stage_metadata={"a": SimpleNamespace(request_ids=logical)})
    state = worker.execute_model_state
    connector = worker.kv_connector_output
    hooks = CudaStageHooksV2(worker)
    result = hooks.prefill_logits(lambda *args: None, scheduled)
    expected = {"a": 9, "b": 2, "c": 5, "d": 0}
    assert result[:, 0].tolist() == [expected[r] for r in logical]
    assert batch.req_ids == list(native)
    worker.postprocess_num_computed_tokens.assert_called_once_with(batch)
    assert worker.execute_model_state is None
    assert worker.kv_connector_output is connector
    hooks.finish_native_output()
    assert worker.kv_connector_output is connector
    worker.postprocess_num_computed_tokens.assert_called_once_with(batch)
    worker.execute_model_state = state
    worker.kv_connector_output = connector
    scheduled.gr_stage_metadata["a"].request_ids = ("a", "a", "c", "d")
    with pytest.raises(ValueError, match="one logit row"):
        CudaStageHooksV2(worker).prefill_logits(lambda *args: None, scheduled)
    assert worker.execute_model_state is None
    assert worker.kv_connector_output is connector
    worker.postprocess_num_computed_tokens.assert_called_once_with(batch)


def test_capture_attention_bounds_are_local_to_v2_pure_prefill() -> None:
    from dataclasses import dataclass

    from vllm_gr.v1.attention.backends.cuda.metadata import (
        CudaBeamAttentionMetadataBuilder,
    )

    @dataclass
    class Common:
        num_actual_tokens: int = 512
        max_query_len: int = 128
        max_seq_len: int = 128

    builder = CudaBeamAttentionMetadataBuilder.__new__(CudaBeamAttentionMetadataBuilder)
    builder._v2_gr_prefill_capture = True
    builder.model_config = SimpleNamespace(max_model_len=2048)
    builder.build = lambda **kw: kw["common_attn_metadata"]
    common = Common()
    bounded = builder.build_for_cudagraph_capture(common)
    assert (bounded.max_query_len, bounded.max_seq_len) == (512, 2048)
    assert common.max_query_len == 128
    builder._v2_gr_prefill_capture = False
    assert builder.build_for_cudagraph_capture(common) is common


def test_retirement_preserves_runner_policy_and_scheduler_output() -> None:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_gr.v1.beam.dispatch import GRRetireMetadata
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import execute_gr_retirement

    scheduled = SchedulerOutput.make_empty()
    scheduled.gr_retire_metadata = GRRetireMetadata("a", 0, 1)
    scheduled.finished_req_ids = {"a", "unrelated"}
    hooks = CudaStageHooksV2(SimpleNamespace())
    hooks.prefill_stage_fence = Mock()
    hooks.consume_native_state = Mock()
    owner = SimpleNamespace(
        closed=False,
        request_release=Mock(),
        hooks=hooks,
        bindings=tuple(SimpleNamespace(native_request_id=r) for r in ("a", "b", "c", "d")),
    )
    worker = SimpleNamespace(_gr_gpu_stage_runner=owner)
    execute_gr_retirement(worker, scheduled)
    cleanup = hooks.consume_native_state.call_args.args[0]
    assert cleanup.finished_req_ids == {"a", "b", "c", "d", "unrelated"}
    assert cleanup is not scheduled
    owner.request_release.assert_called_once()
    assert scheduled.finished_req_ids == {"a", "unrelated"}


def test_stage_replacement_and_capacity_are_runner_specific() -> None:
    graph = Mock()
    worker = SimpleNamespace(_beam_decode_graph=graph)
    hooks = CudaStageHooksV2(worker)
    hooks.prepare_new_adapter(SimpleNamespace(batch_size=2, beam_width=4))
    # Every V2 adapter shares the Worker storage, so captures survive.
    graph.discard_geometry.assert_not_called()
    assert hooks.required_constraint_rows(2, 4) == 8
    assert hooks.specialize_constraint_steps is True


def test_v2_retains_fixed_input_storage_after_model_length_shrinks() -> None:
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import get_v2_runtime

    rows, width = 32, 8
    inputs = SimpleNamespace(
        width=width,
        max_batch=4,
        max_model_len=4096,
        block_size=16,
        input_ids=torch.empty(rows),
        positions=torch.empty(rows),
        slots=torch.empty(rows),
        execution_mask=torch.empty(rows, dtype=torch.bool),
    )
    group = SimpleNamespace(block_size=16, layer_names=["b", "a"])
    worker = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4096),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
    )
    beam = SimpleNamespace(
        state=SimpleNamespace(beam_width=width), workspace=SimpleNamespace(max_batch=4)
    )
    hooks = CudaStageHooksV2(worker)
    first, second = SimpleNamespace(beam=beam), SimpleNamespace(beam=beam)
    for groups in ([], [group, group]):
        worker.kv_cache_config.kv_cache_groups = groups
        with pytest.raises(RuntimeError, match="one uniform KV cache group"):
            hooks.initialize_inputs(first, width)
        assert get_v2_runtime(worker).inputs is None
    worker.kv_cache_config.kv_cache_groups = [group]
    get_v2_runtime(worker).inputs = inputs
    hooks.initialize_inputs(first, width)

    worker.model_config.max_model_len = 3072
    hooks.initialize_inputs(second, rows)
    assert first.full_attention_layer_names == second.full_attention_layer_names == ("b", "a")
    assert first.inputs is second.inputs is inputs
    assert first.input_ids.data_ptr() == second.input_ids.data_ptr() == inputs.input_ids.data_ptr()
    assert len(second.input_ids) == rows
    assert second.inputs.max_model_len == 4096

    group.block_size = 32
    with pytest.raises(RuntimeError, match="fixed input capacity changed"):
        hooks.initialize_inputs(second, rows)
    group.block_size = 16
    worker.model_config.max_model_len = 4097
    with pytest.raises(RuntimeError, match="fixed input capacity changed"):
        hooks.initialize_inputs(second, rows)


@pytest.mark.l2  # type: ignore[misc]
def test_v2_decode_layer_overrides_are_local_to_the_call() -> None:
    from vllm.forward_context import get_forward_context

    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner
    from vllm_gr.v1.worker.cuda.onela_backend import OneLABatch

    native, proxy = object(), SimpleNamespace(pending=None)
    layers = {"fa": object(), "gdn": native}
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context=layers, fast_moe_cold_start=False
        ),
        parallel_config=SimpleNamespace(data_parallel_size=1, use_sequence_parallel_moe=False),
    )
    # Stale worker state must never select a different batch's GDN layers.
    stale = Mock(layers={"gdn": object()})
    worker = SimpleNamespace(vllm_config=config, _gr_gpu_stage_runner=SimpleNamespace(onela=stale))
    positions = torch.arange(4)
    batch = object.__new__(OneLABatch)
    batch.layers = {"gdn": proxy}
    batch._pending = torch.ones(1, 4, dtype=torch.bool)
    batch.paths = torch.empty(1, 8, 1, dtype=torch.int32)
    batch.mrope_num_dims = 3
    owner = SimpleNamespace(
        input_ids=torch.arange(4),
        positions=positions,
        attention={},
        slot_mappings={},
        hooks=CudaStageHooksV2(worker),
        onela=batch,
    )
    seen = []

    def model(input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        seen.append(get_forward_context().no_compile_layers)
        if seen[-1]["gdn"] is proxy:
            mask, paths = proxy.pending
            assert mask is batch._pending
            assert paths.shape == (1, 4, 1)
            assert paths.data_ptr() == batch.paths.data_ptr()
            proxy.pending = None
        return positions

    worker.model = model
    expanded = GPUBeamStageRunner._forward_hidden(owner, False)
    assert expanded.stride() == (0, 1) and expanded.shape == (3, 4)
    assert expanded.data_ptr() == positions.data_ptr()
    assert seen[0] == {"fa": layers["fa"], "gdn": proxy}
    batch.mrope_num_dims = 0
    assert batch.decode_positions(positions) is positions
    owner.onela = None
    assert GPUBeamStageRunner._forward_hidden(owner, False) is positions
    assert seen[1] is layers and layers["gdn"] is native


@pytest.mark.l2  # type: ignore[misc]
def test_v2_onela_finish_requires_successful_decode() -> None:
    from vllm_gr.v1.beam.dispatch import GRStageKind
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner

    stage = SimpleNamespace(kind=GRStageKind.DECODE, beam_params=SimpleNamespace(temperature=1))
    dispatch = SimpleNamespace(entries=(SimpleNamespace(metadata=stage),))
    owner = Mock(previous=None, pending=(dispatch, 0))
    owner.admit.return_value = dispatch
    owner.hooks.decode_logits.side_effect = [RuntimeError("failed projection"), None]
    with pytest.raises(RuntimeError, match="failed projection"):
        GPUBeamStageRunner.execute(owner, Mock(), Mock())
    owner.onela.finish.assert_not_called()
    # A sliced head publishes hidden states and returns None on success.
    GPUBeamStageRunner.execute(owner, Mock(), Mock())
    owner.onela.finish.assert_called_once_with()


pytestmark = pytest.mark.cpu_test
