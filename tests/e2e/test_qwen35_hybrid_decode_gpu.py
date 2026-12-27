# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare OneLA with native per-child recurrent states on real Beam paths."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import (
    _engine_args,
    _full_attention_block_size,
)

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


def _run_decode(model_env: str, max_decode_steps: int) -> None:
    import torch
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.worker.cuda.onela_backend import OneLALayer
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    width = 20
    slots = torch.arange(1, width + 1, dtype=torch.int32, device="cuda")
    meta = SimpleNamespace(non_spec_state_indices_tensor=slots, num_actual_tokens=width)
    private: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prompt: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    step_logits: list[torch.Tensor] = []
    steps = 0
    native = QwenGatedDeltaNetAttention._forward_core_decode_non_spec
    forward = OneLALayer._forward_core
    decode = CudaStageHooksV2.decode_logits
    prefill = CudaStageHooksV2.prefill_logits

    def snapshot(hooks: Any, original: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
        logits = prefill(hooks, original, output, *args, **kwargs)
        worker = hooks.worker
        batch = worker._gr_gpu_stage_runner.onela
        if batch is None:
            return logits
        (request,) = output.scheduled_new_reqs
        mapping = worker._gr_beam_kv_cache_mapping
        for entry in mapping.layers:
            if entry.kv_cache_group_id == mapping.full_attention_group_id:
                continue
            name = entry.layer_name
            (slot,) = request.block_ids[entry.kv_cache_group_id]
            layer = worker.compilation_config.static_forward_context[name]
            conv, ssm = (pool[slot : slot + 1] for pool in layer.kv_cache)
            assert batch.layers[name].conv.data_ptr() == conv.data_ptr()
            assert batch.layers[name].state.data_ptr() == ssm.data_ptr()
            prompt[name] = conv.clone(), ssm.clone()
        return logits

    def native_layer(proxy: Any) -> SimpleNamespace:
        layer = proxy.layer
        return SimpleNamespace(
            kv_cache=private[layer.prefix],
            conv1d=layer.conv1d,
            activation=layer.activation,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            head_k_dim=layer.head_k_dim,
            use_replayssm=False,
        )

    def reference(proxy: Any, mixed_qkv: Any, b: Any, a: Any, core_attn_out: Any) -> None:
        # Let native GDN drive selection with its own per-child states.
        native(native_layer(proxy), mixed_qkv, b, a, core_attn_out, meta)
        proxy.pending = None

    def compare(proxy: Any, mixed_qkv: Any, b: Any, a: Any, core_attn_out: Any) -> None:
        expected = torch.empty_like(core_attn_out)
        # Native convolution can update its input in place.
        native(native_layer(proxy), mixed_qkv.clone(), b, a, expected, meta)
        forward(proxy, mixed_qkv, b, a, core_attn_out)
        assert torch.equal(expected.view(torch.uint8), core_attn_out.view(torch.uint8))

    def advance(hooks: Any, owner: Any) -> Any:
        nonlocal steps
        if steps == 0:
            for name, (conv, ssm) in prompt.items():
                private[name] = (
                    conv.expand(width + 1, -1, -1).contiguous(),
                    ssm.expand(width + 1, -1, -1, -1).contiguous(),
                )
        else:
            # Select full states using only the direct parent. Keep slot zero unused.
            parents = owner.beam.state.history_parent_ids[0, steps].long()
            indices = torch.nn.functional.pad(parents + 1, (1, 0))
            for name, (conv, ssm) in private.items():
                private[name] = conv.index_select(0, indices), ssm.index_select(0, indices)
        logits = decode(hooks, owner)
        if max_decode_steps == 3:
            # Compare every vocabulary column before selection reuses the buffer.
            assert logits is not None and logits.shape == (
                width,
                hooks.worker.model_config.get_vocab_size(),
            )
            step_logits.append(logits.clone())
        steps += 1
        for name, layer in owner.onela.layers.items():
            conv, ssm = prompt[name]
            assert torch.equal(layer.state, ssm)
            assert torch.equal(layer.conv, conv if conv.shape == layer.conv.shape else conv.mT)
        return logits

    with GRLLM(
        **_engine_args(model_env),
        attention_config={"backend": "CUSTOM"},
        gr=dict(
            beam_width=[width],
            candidate_width=[width],
            beam_batch_sizes=[1],
            max_decode_steps=max_decode_steps,
            constraint_mode="none",
            prefix_policy="off",
            prefill_graph_enabled=False,
            beam_graph_enabled=False,
            worker_decision=True,
            dense_prefill="off",
        ),
    ) as llm:
        block = _full_attention_block_size(llm)

        def search(
            length: int, budget: int, *, native_only: bool = False
        ) -> list[tuple[list[int], float]]:
            nonlocal steps
            steps = 0
            private.clear()
            prompt.clear()
            step_logits.clear()
            ids = list(range(length))
            params = BeamSearchParams(
                beam_width=width, max_tokens=budget, ignore_eos=True, temperature=1.0
            )
            with (
                patch.object(CudaStageHooksV2, "prefill_logits", snapshot),
                patch.object(CudaStageHooksV2, "decode_logits", advance),
                patch.object(OneLALayer, "_forward_core", reference if native_only else compare),
            ):
                (result,) = llm.beam_search(
                    [{"prompt_token_ids": ids}], params, output_mode="full", use_tqdm=False
                )
            assert steps == budget - 1 and bool(prompt) == (budget > 1)
            assert len(result.sequences) == width
            assert all(
                s.tokens[:length] == ids and len(s.tokens) == length + budget
                for s in result.sequences
            )
            return [(s.tokens[length:], s.cum_logprob) for s in result.sequences]

        if max_decode_steps == 3:
            # The short suffix path depends on pool capacity, not just max_tokens.
            for length in (block - 1, block, block + 1):
                actual = search(length, 3)
                actual_logits = tuple(step_logits)
                assert actual == search(length, 3, native_only=True), length
                for observed, expected in zip(actual_logits, step_logits, strict=True):
                    assert torch.equal(observed.view(torch.uint8), expected.view(torch.uint8))
        else:
            first = search(2, 3)
            search(block - 1, 8)
            search(3, 1)
            search(block + 1, 2)
            assert search(2, 3) == first


@pytest.mark.parametrize(  # type: ignore[misc]
    "model_env", ["VLLM_GR_QWEN35_MODEL", "VLLM_GR_QWEN35_MOE_MODEL"]
)
@pytest.mark.parametrize("max_decode_steps", [3, 8])  # type: ignore[misc]
@pytest.mark.timeout(900)  # type: ignore[misc]
def test_qwen35_hybrid_decode(model_env: str, max_decode_steps: int) -> None:
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.e2e.test_qwen35_hybrid_decode_gpu",
            model_env,
            str(max_decode_steps),
        ],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
        timeout=840,
    )


if __name__ == "__main__":
    _run_decode(sys.argv[1], int(sys.argv[2]))
