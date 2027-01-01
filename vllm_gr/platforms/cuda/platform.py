# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA platform extensions for GR."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms.cuda import CudaPlatform, CudaPlatformBase

from .. import cuda_family, cuda_platform_plugin
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor

    from vllm_gr.models.beam_model_spec import BeamModelSpec
    from vllm_gr.v1.beam.admission import BeamExecutionMode
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams
    from vllm_gr.v1.core.user_kv_cache import UserKVAdmissionPolicy


def _supports_hybrid_beam(model_spec: BeamModelSpec) -> bool:
    """Check the shared Beam pool and the native GDN prefill kernel requirements."""
    from vllm_gr.models.beam_model_spec import FullAttentionLayerSpec, GDNLayerSpec
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionBackend

    # All Beam pools use one model-wide attention geometry. GDN layers use
    # native state slots and may have a different number of key and value heads.
    full_attention_shapes = set()
    has_gdn = False
    for layer in model_spec.layers:
        if isinstance(layer, FullAttentionLayerSpec):
            if (
                layer.total_num_attention_heads % layer.total_num_kv_heads
                or not CudaBeamAttentionBackend.supports_head_size(layer.head_size)
                or layer.head_size & (layer.head_size - 1)
            ):
                return False
            full_attention_shapes.add(
                (layer.total_num_attention_heads, layer.total_num_kv_heads, layer.head_size)
            )
        elif isinstance(layer, GDNLayerSpec):
            # Native causal_conv1d_fn accepts widths 2..7 and the FLA
            # chunk_delta_h fallback supports key head dimensions up to 256.
            if (
                layer.num_v_heads % layer.num_k_heads
                or not 2 <= layer.conv_kernel_size <= 7
                or layer.head_k_dim > 256
            ):
                return False
            has_gdn = True
        else:
            return False
    return has_gdn and len(full_attention_shapes) == 1


def _cuda_hybrid_execution_mode(
    vllm_config: VllmConfig, model_spec: BeamModelSpec
) -> BeamExecutionMode:
    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.models.beam_model_spec import GDNLayerSpec

    gr = GRConfig.from_vllm_config(vllm_config)
    if (
        vllm_config.device_config.device_type != "cuda"
        or getattr(vllm_config, "use_v2_model_runner", True) is False
        or gr.attention_backend is not GRAttentionBackend.CUSTOM
    ):
        raise ValueError("Hybrid Beam requires CUDA V2 with CUSTOM attention")
    if gr.beam_worker_decision is not True:
        raise ValueError("CUDA hybrid Beam requires worker_decision=True")
    model_config = vllm_config.model_config
    if str(model_config.dtype) != "torch.bfloat16":
        raise ValueError("CUDA hybrid Beam requires BF16")
    # GR owns the Prefill plan. A native mixed graph cannot capture the
    # fresh-prompt GDN contract. Beam Decode has its own independent plan.
    if not model_config.enforce_eager:
        from vllm.config import CompilationMode, CUDAGraphMode

        compilation = vllm_config.compilation_config
        if compilation.mode != CompilationMode.NONE:
            raise ValueError("Hybrid Beam requires native compilation disabled")
        if (
            not gr.deployment.prefill_graph_enabled
            and compilation.cudagraph_mode != CUDAGraphMode.NONE
        ):
            raise ValueError("Hybrid Beam requires GR Prefill enabled or native graphs disabled")
    cache_config = vllm_config.cache_config
    if any(
        getattr(cache_config, name, "auto") not in ("auto", "bfloat16")
        for name in ("cache_dtype", "mamba_cache_dtype")
    ):
        raise ValueError("CUDA hybrid Beam requires BF16 attention and convolution caches")
    if cache_config.mamba_ssm_cache_dtype != "float32" or getattr(
        cache_config, "use_replayssm", False
    ):
        raise ValueError("CUDA hybrid Beam requires FP32 SSM state without ReplaySSM")
    if gr.deployment.dense_prefill != "off":
        raise ValueError("CUDA hybrid Beam does not support dense prefill")
    if gr.beam_max_decode_steps == 1:
        return "prefill_only"
    if any(
        isinstance(layer, GDNLayerSpec) and layer.conv_kernel_size != 4
        for layer in model_spec.layers
    ):
        raise ValueError("CUDA hybrid Beam Decode requires four-tap GDN convolution")
    return "hybrid_decode"


class CudaUserKVAdmissionPolicy:
    """CUDA User KV requests do not require a matching capture at admission."""

    def validate_beam_params(self, params: BeamBatchParams) -> None:
        pass

    def validate_prefill(self, query_tokens: int, kv_tokens: int) -> None:
        pass


class CudaGRPlatform(GRPlatform, CudaPlatform):
    native_platform_type = CudaPlatformBase
    backend_id = "cuda"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend"
    )
    canonical_constraint_backend = cuda_family.CANONICAL_CONSTRAINT_BACKEND
    supports_online_trie_reload = True
    default_worker_decision = cuda_family.DEFAULT_WORKER_DECISION
    supports_unconstrained = cuda_family.SUPPORTS_UNCONSTRAINED
    supports_dynamic_width = cuda_family.SUPPORTS_DYNAMIC_WIDTH
    supports_short_suffix_attention = True

    def get_gr_worker_cls(self) -> str:
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        cuda_family.check_and_update_gr_config(config, "CUDA")

    def get_hybrid_beam_execution_mode(
        self, vllm_config: VllmConfig, model_spec: BeamModelSpec
    ) -> BeamExecutionMode | None:
        if not _supports_hybrid_beam(model_spec):
            return None
        return _cuda_hybrid_execution_mode(vllm_config, model_spec)

    def validate_hybrid_user_kv_startup(self, config: VllmConfig) -> None:
        """Admit only the eager runtime whose resumed Prefill matches a full Prefill."""
        from vllm import envs

        from vllm_gr.config import GRConfig
        from vllm_gr.config.models import ConstraintMode, configured_constraint_mode

        if not envs.VLLM_BATCH_INVARIANT:
            # Default kernels round differently when Prefill runs only the suffix.
            raise ValueError("CUDA hybrid User KV requires VLLM_BATCH_INVARIANT=1")
        if not config.model_config.enforce_eager:
            raise ValueError("CUDA hybrid User KV requires enforce_eager=True")
        if config.model_config.is_moe:
            raise ValueError("CUDA hybrid User KV requires a dense model")
        gr_config = GRConfig.from_vllm_config(config)
        if configured_constraint_mode(gr_config) is not ConstraintMode.NONE:
            raise ValueError("CUDA hybrid User KV requires constraint_mode='none'")
        if 1 not in gr_config.deployment.beam_batch_sizes:
            # Requests with a history run alone. Other sizes can serve ordinary requests.
            raise ValueError("CUDA hybrid User KV requires 1 in gr.beam_batch_sizes")

    def get_user_kv_admission_policy(self, executor: Executor) -> UserKVAdmissionPolicy:
        return CudaUserKVAdmissionPolicy()

    def check_environment(self) -> dict[str, str]:
        from ..compat import check_vllm_runtime

        if cuda_platform_plugin() is None:
            raise RuntimeError("CUDA integration requires the native CUDA platform")

        report = check_vllm_runtime()
        report["platform"] = "cuda"
        return report
