# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""OneLA storage geometry and batch views without a device or model weights."""

import pytest
import torch

from vllm_gr.models.beam_model_spec import (
    BeamModelSpec,
    FullAttentionLayerSpec,
    GDNLayerSpec,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_SPEC = BeamModelSpec(
    "Qwen3_5ForCausalLM",
    "qwen3_5_text",
    False,
    (FullAttentionLayerSpec(0, 4, 2, 8), GDNLayerSpec(1, 2, 4, 8, 16, 4)),
)
_CPU = torch.device("cpu")


@pytest.mark.parametrize(  # type: ignore[misc]
    "batch,tokens", [(1, 2), (1, 3), (2, 5), (2, 8), (4, 5), (4, 8)]
)
def test_compact_workspace_prefix(batch: int, tokens: int) -> None:
    from vllm_gr.v1.worker.cuda.onela_backend import OneLAWorkspace

    storage = OneLAWorkspace(_SPEC, 3, 8, _CPU, max_batch=4)
    assert storage.history.keys() == {1}
    assert storage.history[1].delta.shape == (6, 4, 3, 4, 16)
    written, paths, records = storage.view(batch, 3, tokens)
    slots = tokens - 2
    assert written.shape == (slots * batch, 3)
    assert paths.shape == (batch, 3, slots)
    for field in records[1]:
        assert field.shape[:3] == (slots, batch, 3)
    # A two-axis slice leaves gaps between steps for a partial batch.
    for pool, live in zip(
        (storage.written, storage.paths, *storage.history[1]),
        (written, paths, *records[1]),
        strict=True,
    ):
        assert live.is_contiguous()
        assert pool.untyped_storage().data_ptr() == live.untyped_storage().data_ptr()
        pool.zero_()
        live.fill_(1)
        assert pool.view(-1)[: live.numel()].eq(1).all()
        assert pool.view(-1)[live.numel() :].eq(0).all()


def test_workspace_rejects_overcommit_and_incompatible_binding() -> None:
    from vllm_gr.v1.worker.cuda.onela_backend import OneLAWorkspace

    storage = OneLAWorkspace(_SPEC, 3, 8, _CPU, max_batch=4)
    for batch, width, tokens in ((5, 3, 2), (2, 2, 5), (1, 3, 9), (1, 3, 1)):
        with pytest.raises(ValueError, match="OneLA request"):
            storage.view(batch, width, tokens)

    def validate() -> None:
        storage.validate(_SPEC, max_batch=4, width=3, max_tokens=8, device=_CPU)

    validate()
    history = storage.history[1]
    for key in (
        history.key.half(),
        history.key.to("meta"),
        history.key[:, :, :2],
        history.key.transpose(1, 3).contiguous().transpose(1, 3),
    ):
        storage.history[1] = history._replace(key=key)
        with pytest.raises(ValueError, match="OneLA"):
            validate()
    storage.history = {0: history}
    with pytest.raises(ValueError, match="OneLA"):
        validate()


def test_decode_uses_the_convolution_weight_bound_during_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_gr.v1.worker.cuda import onela_backend

    storage = onela_backend.OneLAWorkspace(_SPEC, 3, 3, _CPU, max_batch=1)
    layer = SimpleNamespace(
        kv_cache=(torch.empty(2, 3, 96), torch.empty(2, 4, 16, 8)),
        conv1d=SimpleNamespace(weight=torch.empty(96, 1, 4), bias=None),
        A_log=torch.empty(4),
        dt_bias=torch.empty(4),
    )
    proxy = onela_backend.OneLALayer(layer, 1, storage.history[1])
    # The offloader may substitute device weights only inside forward().
    layer.conv1d.weight = torch.zeros_like(layer.conv1d.weight)
    conv = Mock()
    monkeypatch.setattr(onela_backend, "onela_conv1d", conv)
    monkeypatch.setattr(onela_backend, "onela_gdn_decode", Mock())
    proxy.pending = (torch.ones(1, 3, dtype=torch.bool), storage.paths.view(1, 3, 1)[:, :, :0])
    x = torch.empty(3, 96)
    proxy._forward_core(x, x, x, x)
    assert conv.call_args.args[1].data_ptr() == layer.conv1d.weight.data_ptr()
    with pytest.raises(RuntimeError, match="no pending"):
        proxy._forward_core(x, x, x, x)
