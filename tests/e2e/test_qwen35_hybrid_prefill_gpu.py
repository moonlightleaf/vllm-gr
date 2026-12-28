# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare Qwen3.5 CUDA V2 Beam prefill with an independent native vLLM run."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests.helpers.qwen35_kv import qwen35_model_config

if TYPE_CHECKING:
    import torch

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]

_WIDTHS = (1, 4, 20)
_MAX_MODEL_LEN = 4096


def _prompts(block_size: int) -> list[list[int]]:
    # Cross both boundaries in one prefill. Repeat the short request after the
    # longest one to catch stale slots or state when the cache is reused.
    assert block_size > 1 and 2 * block_size + 1 < _MAX_MODEL_LEN
    lengths = [17, 128, 200]
    for boundary in (block_size, 2 * block_size):
        lengths.extend((boundary - 1, boundary, boundary + 1))
    lengths.append(_MAX_MODEL_LEN - 1)  # Leave room for the output token.
    return [[4, 5], *(list(range(n)) for n in lengths), [4, 5]]


def _prompt_batches(block_size: int) -> list[list[list[int]]]:
    batches = [[ids] for ids in _prompts(block_size)]
    # Exercise mixed lengths in a single Prefill before reusing the short prompt.
    batches.insert(-1, [list(range(block_size + 1)), [4, 5]])
    return batches


def _full_attention_block_size(llm: Any) -> int:
    from vllm.v1.core.single_type_kv_cache_manager import get_kv_cache_kind
    from vllm.v1.kv_cache_interface import KVCacheSpecKind

    # The scheduler-wide block size can span multiple native cache groups.
    scheduler = llm.llm_engine.engine_core.engine_core.scheduler
    (block_size,) = (
        group.block_size
        for group in scheduler.kv_cache_config.kv_cache_groups
        if get_kv_cache_kind(group.manager_config, group.kv_cache_specs.values())
        is KVCacheSpecKind.FULL_ATTENTION
    )
    return int(block_size)


def _check_block_table(
    metadata: Any, blocks_by_row: list[list[int]], lengths: list[int], block_size: int
) -> None:
    assert metadata.num_actual_tokens == sum(lengths)
    assert metadata.block_size == block_size
    expected: list[int] = []
    for row, (blocks, length) in enumerate(zip(blocks_by_row, lengths, strict=True)):
        assert len(blocks) == len(set(blocks)) == (length + block_size - 1) // block_size
        assert metadata.block_table[row, : len(blocks)].tolist() == blocks
        # Native Prefill packs writes in row order, including nonadjacent pages.
        expected.extend(
            blocks[i // block_size] * block_size + i % block_size for i in range(length)
        )
    assert metadata.slot_mapping[: len(expected)].tolist() == expected


def _check_prefill_cache(
    mapping: Any, output: Any, metadata: dict[str, Any], native_ids: list[str], block_size: int
) -> None:
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR

    (stage,) = getattr(output, GR_STAGE_OUTPUT_ATTR).values()
    by_id = {r.req_id: r for r in output.scheduled_new_reqs}
    assert mapping.full_attention_block_size == block_size
    full_id = mapping.full_attention_group_id
    assert stage.kv_blocks == tuple(tuple(by_id[k].block_ids[full_id]) for k in stage.request_ids)
    # The native runner can sort by length independently of the caller's order.
    requests = [by_id[k] for k in native_ids]
    lengths = [r.prompt_len for r in requests]
    blocks = [list(r.block_ids[full_id]) for r in requests]
    for layer in mapping.layers:
        group_id = layer.kv_cache_group_id
        attn = metadata[layer.layer_name]
        if group_id == full_id:
            _check_block_table(attn, blocks, lengths, block_size)
        else:
            # Each prompt owns one slot per GDN group, even for long prompts.
            slots = []
            for request in requests:
                (slot,) = request.block_ids[group_id]
                slots.append(slot)
            assert len(set(slots)) == len(requests)
            assert attn.num_prefill_tokens == sum(lengths)
            assert attn.prefill_state_indices[: len(slots)].tolist() == slots


def _engine_args(model_env: str) -> dict[str, Any]:
    return dict(
        model=os.environ[model_env],
        language_model_only=True,
        dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        enforce_eager=True,
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_hybrid_kv_cache_manager=False,
        max_num_seqs=2,
        max_num_batched_tokens=_MAX_MODEL_LEN,
        max_model_len=_MAX_MODEL_LEN,
        kv_cache_memory_bytes=1024**3,
        seed=0,
    )


def _run_native(model_env: str, path: Path) -> None:
    import torch
    from vllm import LLM, SamplingParams
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    # Use the public API in a fresh process with the GR plugin disabled.
    llm = LLM(**_engine_args(model_env), logprobs_mode="raw_logits", max_logprobs=-1)
    try:
        assert "vllm_gr.plugin" not in sys.modules
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        params = SamplingParams(
            max_tokens=1, temperature=0.0, ignore_eos=True, detokenize=False, logprobs=-1
        )
        block_size = _full_attention_block_size(llm)
        rows = []
        for prompts in _prompt_batches(block_size):
            inputs = [{"prompt_token_ids": ids} for ids in prompts]
            outputs = llm.generate(inputs, params, use_tqdm=False)
            for ids, output in zip(prompts, outputs, strict=True):
                assert output.prompt_token_ids == ids
                (completion,) = output.outputs
                assert completion.logprobs is not None
                (raw,) = completion.logprobs
                assert len(raw) == vocab_size
                # vLLM returns a map keyed by token ID, in sampling order.
                rows.append(
                    torch.tensor([raw[i].logprob for i in range(vocab_size)], dtype=torch.float32)
                )
        # Score the same stable token IDs with the native V2 sampler. CPU FP32
        # log_softmax can accumulate more than 1e-5 error over this vocabulary.
        logits = torch.stack(rows)
        winners = logits.argsort(dim=-1, descending=True, stable=True)[:, : max(_WIDTHS)]
        logprobs = compute_token_logprobs(logits.cuda(), winners.contiguous().cuda())
        torch.save((block_size, logits, logprobs.cpu()), path)
    finally:
        llm.llm_engine.engine_core.shutdown()


def _check_parity(
    native: torch.Tensor,
    native_logprobs: torch.Tensor,
    actual: torch.Tensor,
    width: int,
    tokens: list[int],
    scores: list[float],
) -> tuple[float, float]:
    import torch

    # Compare every logit before testing selection, including tokens outside Top-K.
    torch.testing.assert_close(actual.float().cpu(), native, rtol=0, atol=0)
    # Equal logits rank by ascending token ID, including ties across the cutoff.
    winners = native.argsort(descending=True, stable=True)[:width]
    assert tokens == winners.tolist(), (tokens, winners.tolist())
    actual_scores = torch.tensor(scores, dtype=torch.float64)
    expected = native_logprobs[:width].double()
    fp64 = native.double().log_softmax(-1)[winners]
    torch.testing.assert_close(actual_scores, expected, rtol=0, atol=1e-5)
    torch.testing.assert_close(actual_scores, fp64, rtol=0, atol=1e-5)
    return (actual_scores - expected).abs().max().item(), (actual_scores - fp64).abs().max().item()


def _run_gr(model_env: str, path: Path, width: int) -> None:
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    gdn = QwenGatedDeltaNetAttention._forward_core
    seen: set[str] = set()
    attention: dict[str, Any] = {}

    def observe(layer: Any, *args: Any, **kwargs: Any) -> Any:
        # The native GDN warmup path also runs the layer but has no metadata.
        if not seen:
            attention.update(get_forward_context().attn_metadata)
        metadata = attention[layer.prefix]
        assert metadata.num_prefills == len(prompts) and metadata.num_decodes == 0
        seen.add(layer.prefix)
        return gdn(layer, *args, **kwargs)

    params = BeamSearchParams(
        beam_width=width, max_tokens=1, temperature=1.0, ignore_eos=True, length_penalty=1.0
    )
    block_size, reference, logprobs = torch.load(path, map_location="cpu", weights_only=True)
    batches = _prompt_batches(block_size)
    with GRLLM(
        **_engine_args(model_env),
        attention_config={"backend": "CUSTOM"},
        gr=dict(
            beam_width=[width],
            candidate_width=[width],
            beam_batch_sizes=[1, 2],
            max_decode_steps=1,
            constraint_mode="none",
            prefix_policy="off",
            prefill_graph_enabled=False,
            beam_graph_enabled=False,
            worker_decision=True,
            dense_prefill="off",
        ),
    ) as llm:
        assert _full_attention_block_size(llm) == block_size
        expected_model = qwen35_model_config(moe=model_env == "VLLM_GR_QWEN35_MOE_MODEL")
        layer_types = expected_model.hf_text_config.layer_types
        model_config = llm.llm_engine.model_config
        assert model_config.is_moe == expected_model.is_moe
        assert list(model_config.hf_text_config.layer_types) == layer_types
        with pytest.raises(ValueError, match="Decode steps"):
            llm.beam_search(
                [{"prompt_token_ids": batches[0][0]}],
                BeamSearchParams(beam_width=width, max_tokens=2, ignore_eos=True),
            )
        assert not llm.llm_engine.has_unfinished_requests()
        runs = []
        errors = []
        sizes = [len(batch) for batch in batches]
        for prompts, native, expected in zip(
            batches, reference.split(sizes), logprobs.split(sizes), strict=True
        ):
            seen.clear()
            attention.clear()
            logits = []
            prefill = CudaStageHooksV2.prefill_logits

            def record(hooks: Any, original: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
                def capture(worker: Any, *a: Any, **kw: Any) -> Any:
                    result = original(worker, *a, **kw)
                    _check_prefill_cache(
                        worker._gr_beam_kv_cache_mapping,
                        output,
                        attention,
                        worker.execute_model_state.input_batch.req_ids,
                        block_size,
                    )
                    return result

                scores = prefill(hooks, capture, output, *args, **kwargs)
                assert getattr(hooks.worker, "_gr_onela_workspace", None) is None
                logits.append(scores.clone())
                return scores

            with (
                patch.object(QwenGatedDeltaNetAttention, "_forward_core", observe),
                patch.object(
                    CudaBeamAttentionImpl,
                    "forward",
                    autospec=True,
                    side_effect=CudaBeamAttentionImpl.forward,
                ) as full_attention,
                patch.object(CudaStageHooksV2, "prefill_logits", record),
                patch.object(CudaStageHooksV2, "decode_logits", side_effect=AssertionError),
            ):
                results = llm.beam_search(
                    [{"prompt_token_ids": ids} for ids in prompts],
                    params,
                    output_mode="full",
                    use_tqdm=False,
                )
            assert len(seen) == layer_types.count("linear_attention")
            assert full_attention.call_count == layer_types.count("full_attention")
            assert not llm.llm_engine.has_unfinished_requests()
            (rows,) = logits
            for ids, result, ref, logp, actual in zip(
                prompts, results, native, expected, rows, strict=True
            ):
                seqs = result.sequences
                assert all(s.tokens[:-1] == ids and s.finish_reason == "length" for s in seqs)
                tokens = [s.tokens[-1] for s in seqs]
                scores = [s.cum_logprob for s in seqs]
                errors.append(_check_parity(ref, logp, actual, width, tokens, scores))
                runs.append((tokens, scores))
                print(
                    f"width={width} batch={len(prompts)} tokens={len(ids)} block_size={block_size} "
                    f"kv_blocks={(len(ids) + block_size - 1) // block_size} "
                    f"native_error={errors[-1][0]:.8g} fp64_error={errors[-1][1]:.8g}"
                )
        assert runs[0] == runs[-1]
        native_errors, fp64_errors = zip(*errors, strict=True)
        print(
            f"width={width} exact_logits={reference.numel()} exact_ids={width * len(runs)} "
            f"max_logprob_error_native={max(native_errors):.8g} "
            f"max_logprob_error_fp64={max(fp64_errors):.8g}"
        )


def _run_engine(model_env: str, path: Path, width: int | None = None) -> None:
    argv = [sys.executable, "-m", "tests.e2e.test_qwen35_hybrid_prefill_gpu", model_env, str(path)]
    env = {**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if width is None:
        env["VLLM_PLUGINS"] = ""
    else:
        argv.append(str(width))
    subprocess.run(argv, env=env, check=True, timeout=840)


@pytest.fixture(  # type: ignore[misc]
    scope="module",
    params=[
        pytest.param("VLLM_GR_QWEN35_MODEL", id="0.8B"),
        pytest.param("VLLM_GR_QWEN35_MOE_MODEL", id="35B-A3B"),
    ],
)
def native_logits(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Path]:
    model_env = request.param
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    # Release the native model before any GR run and reuse its logits across widths.
    path = tmp_path_factory.mktemp("qwen35") / "native.pt"
    _run_engine(model_env, path)
    return model_env, path


@pytest.mark.parametrize("width", _WIDTHS)  # type: ignore[misc]
@pytest.mark.timeout(1800)  # type: ignore[misc]
def test_qwen35_hybrid_prefill(native_logits: tuple[str, Path], width: int) -> None:
    model_env, path = native_logits
    _run_engine(model_env, path, width)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        _run_native(sys.argv[1], Path(sys.argv[2]))
    else:
        _run_gr(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
