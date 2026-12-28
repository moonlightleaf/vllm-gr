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
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
    from vllm_gr.v1.worker.cuda.onela_backend import OneLALayer
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    width = 20
    meta = SimpleNamespace()
    private: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prompt: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prefix_blocks: list[tuple[int, ...]] = []
    step_logits: list[torch.Tensor] = []
    steps = 0
    native = QwenGatedDeltaNetAttention._forward_core_decode_non_spec
    forward = OneLALayer._forward_core
    decode = CudaStageHooksV2.decode_logits
    prefill = CudaStageHooksV2.prefill_logits

    def snapshot(hooks: Any, original: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
        # Project in native row order before GR restores the logical order.
        native_logits: dict[str, torch.Tensor] = {}

        def capture(runner: Any, *a: Any, **kw: Any) -> Any:
            result = original(runner, *a, **kw)
            state = runner.execute_model_state
            inputs = state.input_batch
            rows = runner.model.compute_logits(state.hidden_states[inputs.logits_indices])
            native_logits.update(zip(inputs.req_ids, rows, strict=True))
            return result

        logits = prefill(hooks, capture, output, *args, **kwargs)
        worker = hooks.worker
        (stage,) = getattr(output, GR_STAGE_OUTPUT_ATTR).values()
        assert torch.equal(logits, torch.stack([native_logits[k] for k in stage.request_ids]))
        batch = worker._gr_gpu_stage_runner.onela
        if batch is None:
            return logits
        by_id = {r.req_id: r for r in output.scheduled_new_reqs}
        assert (
            tuple(b.native_request_id for b in worker._gr_gpu_stage_runner.bindings)
            == stage.request_ids
        )
        requests = [by_id[k] for k in stage.request_ids]
        mapping = worker._gr_beam_kv_cache_mapping
        full = mapping.full_attention_group_id
        assert stage.kv_blocks == tuple(tuple(r.block_ids[full]) for r in requests)
        for request in requests:
            # Lookahead can reserve pages beyond the prompt prefix.
            count = (request.prompt_len + block - 1) // block
            prefix_blocks.append(tuple(request.block_ids[full][:count]))
        for entry in mapping.layers:
            if entry.kv_cache_group_id == mapping.full_attention_group_id:
                continue
            name = entry.layer_name
            slots = [r.block_ids[entry.kv_cache_group_id][0] for r in requests]
            layer = worker.compilation_config.static_forward_context[name]
            proxy = batch.layers[name]
            conv, ssm = layer.kv_cache
            assert proxy.prompt_slots.tolist() == slots
            assert proxy.conv.data_ptr() == conv.data_ptr()
            assert proxy.state.data_ptr() == ssm.data_ptr()
            prompt[name] = conv[slots], ssm[slots]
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
        size = len(owner.bindings)
        blocks = owner.prepared.layout["blocks"]
        assert len(prefix_blocks) == size
        for i, row in enumerate(prefix_blocks):
            offset = i * owner.inputs.max_blocks
            assert tuple(blocks[offset : offset + len(row)]) == row
        if steps == 0:
            # Each child begins with the state of its own prompt. Slot zero is unused.
            indices = torch.arange(size, device="cuda").repeat_interleave(width)
            source = prompt
        else:
            parents = owner.beam.state.history_parent_ids[:size, steps].long()
            offsets = torch.arange(size, device="cuda")[:, None] * width
            indices = (offsets + parents + 1).flatten()
            source = private
        indices = torch.nn.functional.pad(indices, (1, 0))
        for name, (conv, ssm) in source.items():
            private[name] = conv.index_select(0, indices), ssm.index_select(0, indices)
        logits = decode(hooks, owner)
        if max_decode_steps == 3:
            # Compare every vocabulary column before selection reuses the buffer.
            assert logits is not None and logits.shape == (
                size * width,
                hooks.worker.model_config.get_vocab_size(),
            )
            step_logits.append(logits.clone())
        steps += 1
        for name, layer in owner.onela.layers.items():
            conv, ssm = prompt[name]
            slots = layer.prompt_slots
            tail = layer.conv[slots]
            assert torch.equal(layer.state[slots], ssm)
            assert torch.equal(tail, conv if conv.shape == tail.shape else conv.mT)
        return logits

    with GRLLM(
        **(_engine_args(model_env) | {"max_num_seqs": 4}),
        attention_config={"backend": "CUSTOM"},
        gr=dict(
            beam_width=[width],
            candidate_width=[width],
            beam_batch_sizes=[1, 2, 4],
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
            lengths: tuple[int, ...], budget: int, *, native_only: bool = False
        ) -> list[list[tuple[list[int], float]]]:
            nonlocal steps
            steps = 0
            private.clear()
            prompt.clear()
            prefix_blocks.clear()
            step_logits.clear()
            rows = len(lengths) * width
            meta.num_actual_tokens = rows
            meta.non_spec_state_indices_tensor = torch.arange(
                1, rows + 1, dtype=torch.int32, device="cuda"
            )
            prompts = [list(range(i * 1000, i * 1000 + n)) for i, n in enumerate(lengths)]
            params = BeamSearchParams(
                beam_width=width, max_tokens=budget, ignore_eos=True, temperature=1.0
            )
            with (
                patch.object(CudaStageHooksV2, "prefill_logits", snapshot),
                patch.object(CudaStageHooksV2, "decode_logits", advance),
                patch.object(OneLALayer, "_forward_core", reference if native_only else compare),
            ):
                results = llm.beam_search(
                    [{"prompt_token_ids": ids} for ids in prompts],
                    params,
                    output_mode="full",
                    use_tqdm=False,
                )
            assert steps == budget - 1 and bool(prompt) == (budget > 1)
            outputs = []
            for result, ids in zip(results, prompts, strict=True):
                assert len(result.sequences) == width
                assert all(
                    s.tokens[:-budget] == ids and len(s.tokens) == len(ids) + budget
                    for s in result.sequences
                )
                outputs.append([(s.tokens[-budget:], s.cum_logprob) for s in result.sequences])
            return outputs

        if max_decode_steps == 3:
            # The short suffix path depends on pool capacity, not just max_tokens.
            for lengths in (
                (block - 1,),
                (block,),
                (block + 1,),
                (block + 1, 1),
                (block + 1, 1, block - 1, block),
            ):
                actual = search(lengths, 3)
                actual_logits = tuple(step_logits)
                assert actual == search(lengths, 3, native_only=True), lengths
                for observed, expected in zip(actual_logits, step_logits, strict=True):
                    assert torch.equal(observed.view(torch.uint8), expected.view(torch.uint8))
        else:
            first = search((2,), 3)
            search((block - 1,), 8)
            search((block + 1, 1, 3, block - 1), 8)
            # Replay multiple steps with both batch and history below capacity.
            search((block + 1, 1), 5)
            search((3, 1), 1)
            search((block + 1,), 2)
            search((1, 1), 2)
            assert search((2,), 3) == first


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
