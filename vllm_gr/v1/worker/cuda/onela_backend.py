# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Borrow native GDN Prefill slots for one fixed-width CUDA Beam session."""

from __future__ import annotations

from typing import Any

import torch

from vllm_gr.models.beam_model_spec import BeamModelSpec, GDNLayerSpec
from vllm_gr.ops.cuda.onela_ancestry import resolve_onela_parents
from vllm_gr.ops.cuda.onela_conv import onela_conv1d
from vllm_gr.ops.cuda.onela_gdn import OneLAHistory, onela_gdn_decode
from vllm_gr.v1.worker.cuda.gr_inputs import ERROR_DISPATCH_STATE


def _history_layout(layer: GDNLayerSpec) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    """Feature dimensions and dtypes in OneLAHistory field order."""
    hk, hv = layer.num_k_heads, layer.num_v_heads
    k, v = layer.head_k_dim, layer.head_v_dim
    return (
        ((2 * hk * k + hv * v,), torch.bfloat16),
        ((hv,), torch.float32),
        ((hv, v), torch.float32),
        ((hk, k), torch.float32),
    )


class OneLAWorkspace:
    """Model-owned storage shared by successive, fully drained stage owners."""

    def __init__(
        self,
        spec: BeamModelSpec,
        width: int,
        max_tokens: int,
        device: torch.device,
        *,
        max_batch: int,
    ) -> None:
        if max_batch < 1 or width < 1 or max_tokens < 2:
            raise ValueError("Invalid OneLA workspace capacity")
        self.max_batch = max_batch
        self.width = width
        self.max_tokens = max_tokens
        self.device = device
        # Prefill selects the first token. The last Decode has no consumers.
        slots = max_tokens - 2
        self.written = torch.empty((slots * max_batch, width), dtype=torch.bool, device=device)
        self.paths = torch.empty(slots * max_batch * width, dtype=torch.int32, device=device)
        self.history: dict[int, OneLAHistory] = {}
        for layer in spec.layers:
            if isinstance(layer, GDNLayerSpec):
                self.history[layer.layer_idx] = OneLAHistory(
                    *(
                        torch.empty((slots, max_batch, width, *tail), dtype=dtype, device=device)
                        for tail, dtype in _history_layout(layer)
                    )
                )

    def validate(
        self,
        spec: BeamModelSpec,
        *,
        max_batch: int,
        width: int,
        max_tokens: int,
        device: torch.device,
    ) -> None:
        """Check the model-owned buffers once when binding native KV storage."""
        if (self.max_batch, self.width, self.max_tokens, self.device) != (
            max_batch,
            width,
            max_tokens,
            device,
        ):
            raise ValueError("OneLA workspace capacity or device changed")

        def check(field: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            if (
                field.device != device
                or field.shape != shape
                or field.dtype != dtype
                or not field.is_contiguous()
            ):
                raise ValueError("Invalid OneLA workspace tensor")

        slots = max_tokens - 2
        check(self.written, (slots * max_batch, width), torch.bool)
        check(self.paths, (slots * max_batch * width,), torch.int32)
        layers = {x.layer_idx: x for x in spec.layers if isinstance(x, GDNLayerSpec)}
        if self.history.keys() != layers.keys():
            raise ValueError("OneLA workspace does not match the GDN layers")
        for idx, layer in layers.items():
            for field, (tail, dtype) in zip(self.history[idx], _history_layout(layer), strict=True):
                check(field, (slots, max_batch, width, *tail), dtype)

    def view(
        self, batch_size: int, width: int, max_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, OneLAHistory]]:
        """Bind compact prefixes before the first write of a fixed-member batch."""
        if (
            not 1 <= batch_size <= self.max_batch
            or width != self.width
            or not 2 <= max_tokens <= self.max_tokens
        ):
            raise ValueError("OneLA request exceeds the model workspace")
        slots = max_tokens - 2
        rows = slots * batch_size
        paths = self.paths[: rows * width].view(batch_size, width, slots)
        if batch_size == self.max_batch and max_tokens == self.max_tokens:
            return self.written, paths, self.history

        def compact(field: torch.Tensor) -> torch.Tensor:
            if batch_size == self.max_batch:
                return field[:slots]
            # The kernels stride between steps by the live batch size.
            tail = field.shape[2:]
            pool = field.view(field.size(0) * self.max_batch, *tail)
            return pool[:rows].view(slots, batch_size, *tail)

        history = {
            idx: OneLAHistory(*(compact(field) for field in records))
            for idx, records in self.history.items()
        }
        return self.written[:rows], paths, history

    @property
    def device_memory_bytes(self) -> int:
        records = sum(t.nbytes for history in self.history.values() for t in history)
        return records + self.written.nbytes + self.paths.nbytes


class OneLALayer:
    """Decode-only target for vLLM's qwen_gdn_attention_core custom op."""

    def __init__(self, layer: Any, slot: int, records: OneLAHistory) -> None:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        conv, ssm = layer.kv_cache
        if not 0 < slot < min(conv.size(0), ssm.size(0)):
            raise ValueError("OneLA requires a live, non-null GDN slot")
        self.layer = layer
        self.state = ssm.narrow(0, slot, 1)
        # Keep page padding outside the view. SD stores channels at unit stride.
        self.conv = conv.narrow(0, slot, 1)
        if not is_conv_state_dim_first():
            self.conv = self.conv.transpose(1, 2)
        self.records = records
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None

    def _forward_core(
        self, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, core_attn_out: torch.Tensor
    ) -> None:
        if self.pending is None:
            raise RuntimeError("OneLA layer has no pending Decode step")
        active, paths = self.pending
        mixed = onela_conv1d(
            mixed_qkv,
            self.layer.conv1d.weight.squeeze(1),
            self.layer.conv1d.bias,
            self.conv,
            self.records.raw[: paths.size(2)],
            paths,
            active,
        )
        onela_gdn_decode(
            self.state,
            mixed,
            mixed_qkv,
            a,
            b,
            self.layer.A_log,
            self.layer.dt_bias,
            self.records,
            paths,
            active,
            core_attn_out,
        )
        self.pending = None


class OneLABatch:
    """One request's read-only prompt views and append-only Decode records."""

    def __init__(self, worker: Any, request: Any, width: int, max_tokens: int) -> None:
        mapping = worker._gr_beam_kv_cache_mapping
        self.mrope_num_dims = worker.model_config.mrope_num_dims
        native = worker.compilation_config.static_forward_context
        storage: OneLAWorkspace = worker._gr_onela_workspace
        self.written, self.paths, history = storage.view(1, width, max_tokens)
        self.layers: dict[str, OneLALayer] = {}
        self.step = 0
        for entry in mapping.layers:
            if entry.kv_cache_group_id == mapping.full_attention_group_id:
                continue
            ids = request.block_ids[entry.kv_cache_group_id]
            if len(ids) != 1:
                raise ValueError("OneLA requires one native slot per GDN group")
            name = entry.layer_name
            self.layers[name] = OneLALayer(native[name], ids[0], history[entry.layer_idx])

    def decode_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Text tokens share one position across the model's M-RoPE axes."""
        if not self.mrope_num_dims:
            return positions
        return positions.expand(self.mrope_num_dims, -1)

    @classmethod
    def from_prefill(cls, worker: Any, output: Any, stage: Any) -> OneLABatch:
        # With prefix caching and chunking disabled, the Host block table
        # identifies the same stable slots as prefill_state_indices on GPU.
        requests = output.scheduled_new_reqs
        if len(requests) != 1 or (requests[0].req_id,) != tuple(stage.request_ids):
            raise ValueError("OneLA requires one complete native Prefill")
        request = requests[0]
        if (
            request.num_computed_tokens != 0
            or output.num_scheduled_tokens[request.req_id] != request.prompt_len
            or len(request.block_ids) != len(worker._gr_beam_kv_cache_mapping.groups)
        ):
            raise ValueError("OneLA requires a complete prompt and all native cache groups")
        params = stage.beam_params
        return cls(worker, request, params.beam_width, params.max_tokens)

    def prepare(self, state: Any, active: torch.Tensor, step: int | None) -> None:
        if (
            step is None
            or step != self.step
            or any(x.pending is not None for x in self.layers.values())
        ):
            raise RuntimeError("OneLA requires consecutive Decode steps")
        paths = resolve_onela_parents(
            state.history_parent_ids[:1],
            active,
            self.written,
            self.paths,
            state.error_code[:1],
            step,
            ERROR_DISPATCH_STATE,
        )
        pending = (active, paths)
        for layer in self.layers.values():
            layer.pending = pending

    def finish(self) -> None:
        if any(layer.pending is not None for layer in self.layers.values()):
            raise RuntimeError("OneLA Decode skipped a GDN layer")
        self.step += 1
