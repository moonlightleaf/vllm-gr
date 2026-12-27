# Asynchronous scheduling

Each beam Decode consumes token IDs selected by the previous stage. EngineCore
can issue the next stage before the worker acknowledges the previous one, so
the CUDA worker prepares the next input layout while the GPU is still selecting
beams. Selected tokens stay on the device. CUDA and Ascend share the scheduler
but implement the handoff differently.

## Scheduling model

### Scheduler selection

With Beam enabled, GR selects `GRAsyncScheduler` for vLLM's standard
`AsyncScheduler`. Native FCFS and priority policies remain available.
Engines without Beam keep their native scheduler selection.

A platform that needs a vendor scheduling pass can return an importable,
module-level class from `GRPlatform.get_gr_scheduler_cls(native_scheduler_cls)`:

```python
class VendorGRScheduler(GRSchedulerMixin, VendorAsyncScheduler):
    pass
```

Return the same class for both `VendorAsyncScheduler` and `VendorGRScheduler`
so the EngineCore recheck is idempotent. Return `None` for other classes.
GR writes the path to an engine-local scheduler config. Keep the mixin first
and inherit its `schedule()` so GR admission wraps one vendor pass through
`super()`. Verify the vendor's queue, cancellation and completion behavior
before opting in. Undeclared custom schedulers fail at Beam startup.

### Batch ownership

The GR scheduler gives one fixed batch at a time ownership of native
scheduling. With the default FCFS policy, waiting batches are selected in
submission order. With the priority policy, the first request in each batch
sets its order by numeric priority, arrival time and request ID. Lower
priority values are selected first. While a batch owns execution, the native
scheduler can see and schedule only that batch's members: ordinary requests
are held back, and any allocation outside the owner raises. Up to two stages
of the owning batch can await acknowledgement. The scheduler selects waiting
batches when unpaused and can reconsider its selection until the first stage
is issued.

### Native request accounting

The native scheduler tracks one request per prompt and allocates paged KV for
the prompt plus every reserved Decode position in the first allocation. Prefill
selects the first token for each retained beam. Each subsequent Decode advances
the native request by one position while the worker evaluates that request's
surviving beams.

For a 128-token prompt and a three-token output, the reservation covers 130
positions: the prompt plus two Decode inputs. Cached prefix blocks count toward
that reservation. The scheduler rejects a batch whose full extent exceeds the
model context or the KV block pool, and rejects a native split of the batch or
a partial Prefill after generation has started.

## CUDA dispatch timeline

Preparing the layout for step *k+1* depends on the scheduled shape, and running
its forward depends on the tokens selected at step *k*. The figure follows two
nonterminal steps from left to right; arrows show dependencies. The status copy
uses its own stream.

![Swimlane timeline: the worker host prepares layout k+1 while the compute stream selects tokens for k, and the copy stream records status.](../../assets/async_scheduling_timeline.svg)

| Color | Meaning |
| --- | --- |
| Green | Execution context: worker host, compute stream or copy stream. |
| Pink | Sampling and token selection. |
| Orange | Host layout preparation and the next Decode. |
| Cyan | Status copy on its own stream. |

The CUDA ModelRunner V2 can update native request state as soon as the first
Decode layout is ready. Native Prefill builds a fresh `InputBatch` for every
step, so the native-output fence over Prefill inputs is a no-op. GR Decode
still reuses two pinned host slots and waits for a slot's previous H2D copy
when necessary before overwriting it.

## Ascend stage execution

One Ascend runner handles every stage of the batch. It samples its pending
forward before accepting another stage, returns a receipt to EngineCore and
keeps the selected token IDs on the NPU. Two prompts with input width three
advance one position each in the scheduler and produce six physical Decode
rows. See [Ascend Decode execution](npu_decode_execution.md).

## Completion and cancellation

![Beam session lifecycle: normal completion moves through Admitted, Owned, Issuing and Draining. Retirement follows confirmed release, with a separate cleanup step when needed. Dashed red paths show queued and active cancellation.](../../assets/async_scheduling_lifecycle.svg)

| Color or line | Meaning |
| --- | --- |
| Green | Admitted batch. |
| Pink | Ownership and release bookkeeping. |
| Orange | Stage issue or drain. |
| Cyan | Retired terminal state. |
| Dashed red | Cancellation path. |

EngineCore delivers the terminal result after issued stages drain and the
worker confirms release for the matching session and owner generation. On
Ascend, final sampling starts the device-to-host copy. When the consumer calls
[`get_output()`](../../../vllm_gr/platforms/npu/async_output.py), it waits for
the copy event, formats the result, releases the session and sets
`resources_released` in the receipt. If stages have drained but the worker
still owns resources, the scheduler issues a zero-token cleanup and waits for
its acknowledgement. The native member requests are then finished and
suppressed; the frontend-visible finish reason is synthesized as `LENGTH` on
success and `ERROR` on failure.

A queued cancellation can finish immediately. For an active cancellation, the
scheduler stops issuing stages, drains outstanding work, discards a late
success and releases the owner before admitting the next batch. See
[Beam state lifetime](../module/beam_state.md#streams-graphs-and-retirement).

## Hybrid Beam Prefill and Decode

The Scheduler and Worker each build a [BeamKVCacheMapping](../../../vllm_gr/v1/beam/kv_cache_mapping.py)
from their local vLLM `KVCacheConfig`. The mapping follows decoder indices
and the actual `AttentionSpec` and `MambaSpec` entries in each group.
For Gated DeltaNet (GDN), vLLM's `MambaStateShapeCalculator` determines
the expected convolution and recurrent state shapes, including convolution
axis order. The CUDA Worker checks the tensors against these entries and
the dtypes from `MambaStateDtypeCalculator` before making the pools available.
Each SSM slot must be contiguous and disjoint from the next. Backends that
use vLLM's `scatter_states` also require a 16-byte aligned starting offset
and stride between slots. Aligned padding between slots is valid.

Prefill produces the first output token. The native coordinator reserves
the prompt and `max_tokens - 1` lookahead tokens, including full-attention
pages crossed during Decode. Native metadata retains every group. Only the
full-attention block IDs appear in `GRStageMetadata.kv_blocks`.

With one complete prompt, no prefix caching and no speculative decoding,
each GDN group has one stable slot. Each dispatch pins every cache group
until its work completes. The Worker uses the Host block IDs to select
read-only views of the same slots that native Prefill writes. The FP32
recurrent matrix keeps its native `[1, HV, V, K]` layout. The BF16
convolution tail uses `[1, C, 3]` with the native strides. A sequence-first
cache only needs a view that swaps the last two axes. Neither path copies
the prompt state or reads a device index back to the Host.

[OneLA](../../../vllm_gr/v1/worker/cuda/onela_backend.py) replaces only
the GDN core in the current Decode forward context. Projections, gating,
normalization and the MLP stay in the model. Full attention uses the Beam
prefix and suffix pools. At each step, the Worker resolves direct selection
parents once into a shared `[1, width, step]` path that excludes the Prefill
root. A live branch pointing to an unwritten row reports a dispatch error.

For multi-token hybrid deployments, model loading reserves the OneLA
workspace and one Beam attention context before KV memory profiling.
Both use the prewarmed postprocess capacity. Only full-attention layers
receive suffix K/V pools. KV initialization validates both allocations
against the model and the native cache groups before publishing the
context and layer indices. Replacing the native cache invalidates the
bindings and prompt views. After the previous owner drains, a new
binding can reuse the same model-owned storage. Uniform models and
single-token deployments keep their usual context initialization.

Each GDN layer stores BF16 raw convolution inputs and FP32 decay, delta
and normalized key records. Each field is contiguous in step, request,
Beam and feature order. The capacity is `max_decode_steps - 2` records per
Beam for multi-token deployments. A shorter request uses a prefix view.
The final Decode writes no record. Only the current stage owner can use
this workspace. Retirement drops the prompt views after the Worker and
output consumers drain, so the next session can reuse the buffers.

## Configuration

Use the [asynchronous scheduling settings and token budgets](../../configuration/README.md#asynchronous-scheduling).

## Performance

Use the [Beam performance workload](../../benchmarking/throughput.md#controlled-beam-latency) to
measure a specific scheduler revision. Keep the model, prompt, batch size,
beam width and Prefill mode fixed across runs. The workload reports JSON
timings and does not emit a timeline; use an external profiler to check whether
host preparation overlaps the previous GPU stage.

## Validation

The [OneRec scheduler system test](../../../tests/e2e/test_onerec_scheduler_gpu.py)
covers offline and online execution on CUDA ModelRunner V2, including retirement
at result delivery. On Ascend, the
[stage tests](../../../tests/ascend/test_gr_stage.py) check session ownership
and constraint leases. The [output tests](../../../tests/ascend/test_async_output.py)
check that retirement drains pending output exactly once. The
[dynamic-width test](../../../tests/e2e/test_dynamic_beam_npu.py) covers eager
and graph execution.

## Source map

| File | Responsibility |
| --- | --- |
| [GR scheduler](../../../vllm_gr/v1/core/sched/beam_async_scheduler.py) | Stage issue, ownership filtering, acknowledgements and retirement. |
| [CUDA stage runner](../../../vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py) | Orders device work and status copies. |
| [CUDA hooks](../../../vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py) | Native Prefill builds a fresh `InputBatch`, so the Prefill fence is a no-op; GR Decode reuses pinned host slots. |
| [Ascend Beam runner](../../../vllm_gr/platforms/npu/beam_runner.py) | Executes and samples a pending stage. |

[Beam batch execution](beam_batch_execution.md#validation-boundaries) defines
admission. The [constraint-table example](../../configuration/constraint_tables.md#configure-the-engine) shows
a complete request.
