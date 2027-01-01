# ModelRunner V2 multi-batch execution

CUDA ModelRunner V2 executes a Beam batch as one owner. Each prompt
retains a native request, and the worker produces one `GRWorkerResult` per
session (batch) carrying the per-item results. The scheduler counts logical
requests; the worker allocates the expanded Decode rows. See
[Beam batch execution](../feature/beam_batch_execution.md) for admission,
widths and generation limits; the [constraint-table example](../../configuration/constraint_tables.md#configure-the-engine)
covers engine setup. See
[ModelRunner selection](../../configuration/README.md#modelrunner-selection)
for the supported CUDA and Ascend runtimes.

## Reuse of native vLLM

Native `RequestState` and `BlockTables` own the request and KV data, including
Prefix Cache and block tables. For an eligible all-new Prefill batch, `CudaGRModelRunnerV2.add_requests` registers the batch itself through the same native
helpers and skips native sampler initialization. Other dispatches fall through
to native registration. At Decode, GR derives the expanded slot mapping from
native block IDs.

Eligibility is checked for every member before changing slots. Mixed or
unsupported batches retain native registration. Native input preparation can
reorder members; GR gathers the last-token logits in the original request order
before constrained selection.

## CUDA stage hooks contract

The [CUDA hooks](../../../vllm_gr/v1/worker/cuda/gpu_stage_hooks.py) bind
runner-specific input preparation, native output completion and graph policy.
The shared stage runner owns pending dispatches, cancellation and retirement.
Native output bookkeeping completes after submission and before pending state
is cleared. An asynchronous consumer keeps its owner alive until it consumes
the output. Retirement removes all native request IDs in the batch.

### Decode storage

ModelRunner V2 uses views of fixed worker-owned Decode storage
(`V2InputBuffers`) across all batch sizes and dynamic Beam widths, and prepares
configured `(batch_size, width)` shapes at startup. For dynamic Beam,
`gr.decode_graph_widths` adds extra Decode input widths to the maximum
width for each admitted batch size (at most eight distinct widths in total).
Hybrid Beam uses the same widths for memory profiling and startup capture.
The model owns one OneLA workspace and the maximum-width attention pool.
Retiring the profiling graphs releases their additional width pools.

Capture starts with the largest admitted row count (`batch_size * width`)
and works down across both fixed and dynamic plans so native scratch grows
before smaller graphs bind it. Failure diagnostics retain deployment order.
Changing batch size or switching between fixed and dynamic Beam schedules
selects a compatible graph or eager execution. V2 retains existing graphs
and captures new widths on demand up to the eight-width limit. Additional
widths run eagerly. Only successful captures publish a registry entry, so
eager fallback leaves no empty entries. Unused dynamic KV stage pools are
pruned between sessions.

An unsupported capture can fall back per `(batch_size, width)` shape after
cleanup and a device-health check. The `fallback_shapes` field in
`gr_graph_status()` reports per-shape startup refusals. Losing a graph
recorded as successfully captured at startup is an error and does not silently
recapture. Profiled prefix-length buckets have a separate
[capture policy](../feature/cuda_decode_attention.md#decode-graphs-and-fallback).

## Resource lifetime

When CUDA Beam Decode has startup batches, V2 initializes prefix calibration
before native graph capture. Destroying a temporary calibration graph can
release a cuBLAS workspace on its capture stream. A Prefill graph captured
earlier on that stream could then replay with a stale address. Decode startup
reuses the worker's calibration result, including when calibration is disabled.

CUDA and ROCm leave KV cache selection to vLLM for multi-request FULL graphs.
Fixed KV can run a temporary graph memory profile before serving capture.
Extensible KV skips that pass, and Fixed KV can skip it too. Both paths use
the same calibration order regardless of profiling or a cached YAML file.

V2 Decode replay checks the captured model, context and input storage.
Reload and shutdown require dispatch and output-consumer drain
before they invalidate the Prefill and Decode bindings; a live borrower is
rejected. A subsequent capture uses fresh output storage.
`profile_cudagraph_memory` re-runs the GR capture plan and closes the V2
runtime in its `finally`, which deletes the runtime and the Decode graph.
An empty Prefill capture grid still profiles the memory required by any
configured Beam Decode graphs.

The V2 runner also has these limits:

- A legacy `beam_data` frame fails fast with a `ValueError` naming both
  remediations.
- Startup Decode capture covers only configured batch sizes that fit
  the effective Beam admission limit.
- Decode capture is disabled when `beam_max_decode_steps <= 1`, because a
  one-token session completes in Prefill and never replays a Decode graph.
- A runtime capture refusal is recorded per `(batch_size, width,
  prefix_length_bucket)` geometry for the runtime generation; replay of a
  refused geometry stays eager for the rest of that generation.

## Configuration and limits

Use the shared [Beam admission contract](../feature/beam_batch_execution.md#validation-boundaries)
and [CUDA Prefill capture requirements](../feature/cuda_prefill_graph.md#capture-shape-selection).
The entry points use this runner without a setting; see the
[ModelRunner selection](../../configuration/README.md#modelrunner-selection).

## Validation

| Test | Coverage |
| --- | --- |
| [Worker lifecycle tests](../../../tests/kernels/test_beam_stage_lifecycle_gpu.py) | Completion, cancellation and retirement. |
| [Multibatch graph tests](../../../tests/kernels/test_v2_multibatch_graphs_gpu.py) | Batch switching and replay. |
| [V2 patch tests](../../../tests/v1/worker/test_model_runner_v2_patch_gpu.py) | Input adaptation and native output completion. |
| [Stage binding tests](../../../tests/v1/worker/test_model_runner_stage_binding.py) | Concrete Runner stage dispatch and execute/sample ownership. |

## Source map

| File | Responsibility |
| --- | --- |
| [Stage hooks](../../../vllm_gr/v1/worker/cuda/gpu_stage_hooks.py) | Define runner-specific input, output and graph policy. |
| [CUDA stage runner](../../../vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py) | Owns pending dispatches, status copies and retirement. |
| [V2 resources](../../../vllm_gr/v1/worker/cuda/v2/gpu_model_runner_v2_resources.py) | Owns the V2 runtime, Decode graphs and cleanup checks. |
| [V2 ModelRunner](../../../vllm_gr/v1/worker/cuda/v2/model_runner.py) | Owns the concrete GR Runner subclass and its native lifecycle integration. |
| [V2 runner adaptation helpers](../../../vllm_gr/v1/worker/cuda/v2/gpu_model_runner_v2_patch.py) | Adapt native input preparation and output completion. |
| [GR startup](../../../vllm_gr/v1/worker/gr_startup.py) | Decides which capture sizes and widths are installed at startup. |
