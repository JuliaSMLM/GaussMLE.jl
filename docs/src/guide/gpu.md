# GPU Support

GaussMLE.jl accelerates fitting on CUDA or AMD GPUs through KernelAbstractions.jl.
AMD support requires loading AMDGPU. Memory polling and retries support shared GPU use;
CUDA also checks contention through NVML when available.

## Quick Start

```julia
using GaussMLE

# Auto-detect backend (default: uses GPU if available, falls back to CPU)
fitter = GaussMLEConfig()

# Force CPU
fitter = GaussMLEConfig(backend = :cpu)

# Force GPU (errors immediately if no functional GPU is found)
fitter = GaussMLEConfig(backend = :gpu)

# Auto with custom timeout
fitter = GaussMLEConfig(backend = :auto, auto_timeout = 300.0)
```

## Backend Selection

The `backend` parameter controls compute device selection:

| Backend | Behavior | On timeout |
|---------|----------|------------|
| `:auto` (default) | Try GPU, fall back to CPU | Warning + CPU fallback |
| `:cpu` | Always CPU, no GPU interaction | N/A |
| `:gpu` | Require GPU | Error |

GPU modes prefer CUDA whenever `CUDA.functional()`. Otherwise they use a functional
AMD GPU when AMDGPU is loaded.

If neither vendor is functional, `:gpu` errors immediately and `:auto` uses CPU
without a warning. Timeouts govern resource waits and retries only after a functional
vendor is found; a timeout in `:auto` warns before falling back to CPU. Only resource
errors (out of memory, context creation) are retried; any other GPU error rethrows under
`:gpu` and falls back to the CPU under `:auto`.

All six PSF models, including `SplinePSFModel` and `JointSplinePSFModel`, follow these backend rules.

### Spline Table Transfer

`SplinePSFModel` builds its pixel-integral coefficient table on the host. Adapt moves
that table to the selected CUDA or AMD GPU before the first batch. All batches in a fit
share it; a retry after a resource error transfers it again because the device or context
may have changed. GPU memory polling includes the table's storage requirement.

CPU fitting uses the same table (through POCL's device-array view under
KernelAbstractions 0.10). The kernel model contains no point callable: fit, derivatives
and CRLB all read the same coefficients.
A value/derivative evaluation gathers 4 × 4 × 4 coefficients once; the initial z scan
uses a value-only gather. Coefficients occupy
`4 * prod(size(model.pixel_psf.coefficients))` bytes, typically about 5 to 10 MiB for a
PSFLearning export, in addition to the batched ROI and result arrays.

### Timeout Configuration

| Field | Default | Description |
|-------|---------|-------------|
| `auto_timeout` | `300.0` | Seconds for resource waits and retries in `:auto` mode |
| `gpu_timeout` | `Inf` | Seconds for resource waits and retries in `:gpu` mode |
| `on_wait` | `nothing` | Progress callback `(elapsed, available, required) -> nothing` |

```julia
# Auto mode: with a functional GPU, wait/retry up to 5 min, then fall back to CPU
fitter = GaussMLEConfig(backend = :auto, auto_timeout = 300.0)

# Explicit GPU: with a functional GPU, wait/retry up to 60s, then error
fitter = GaussMLEConfig(backend = :gpu, gpu_timeout = 60.0)

# Progress callback for monitoring waits
fitter = GaussMLEConfig(
    backend = :auto,
    auto_timeout = 60.0,
    on_wait = (elapsed, available, required) ->
        @info "Waiting for GPU" elapsed=round(elapsed, digits=1) available=Base.format_bytes(available)
)
```

## AMD GPUs (ROCm)

CUDA support comes with GaussMLE. AMD support is a package extension: add AMDGPU to
your environment once and load it before `fit`:

```julia
using Pkg; Pkg.add("AMDGPU")  # once per environment

using GaussMLE
using AMDGPU

smld, info = fit(batch, GaussMLEConfig(backend = :gpu))
```

From version 2.12, AMDGPU uses a ROCm it downloads, not one installed on the computer.
Under WSL2 that download fails, because AMDGPU cannot detect the GPU's architecture there,
and `AMDGPU.functional()` returns false. With AMDGPU 2.12 or newer, select the installed
ROCm once per environment, then restart Julia (AMDGPU 2.10 and 2.11 have no such setting
and use the installed ROCm):

```julia
using AMDGPU
AMDGPU.set_rocm_version!(local_rocm = true)  # stored in the environment's LocalPreferences.toml
```

Both `:gpu` and `:auto` support AMD. CUDA wins when both vendors are functional.
`info.backend` is `:gpu` on either vendor, and `info.device_id` is a 0-based index.
Tested on a Radeon 780M under WSL2 with ROCm 10.1 and AMDGPU 2.12, set to use that installed
ROCm. On AMD the kernel runs
in workgroups of 64 ROIs: the size AMDGPU chooses itself put a large batch in one
workgroup of up to 1024, which never ran on that GPU.

Memory waits query HIP free memory on each visible AMD device. There is no NVML-style
contention check on AMD: ROCm under WSL has no SMI process/utilization data. On success,
the fit frees its device arrays and the HIP pool's cached memory is reclaimed. Failure cleanup performs full garbage
collection, then attempts synchronization and HIP pool reclamation on the failed
device, restoring the previous device afterward. HIP cleanup errors are ignored;
other errors propagate. No CUDA-style primary context is released.

## GPU Scheduling System

### The Problem

When multiple Julia processes share a GPU server, device selection can cause failures.
CUDA examples include:

- **Context creation OOM**: `CUDA.device!(i)` creates a CUDA context (~300 MB - 6 GB), which can OOM if another process is using the GPU
- **Memory pool retention**: CUDA.jl's memory pool holds freed arrays, making NVML report memory as "used" even when no GPU arrays exist
- **TOCTOU races**: Free memory looks sufficient during the check, but another process grabs it before context creation completes

### Solution: Unified Retry Loop

GaussMLE uses a single retry loop in `_run_mle_kernel!` that handles the GPU resource failure modes uniformly:

```
while !gpu_succeeded && before deadline:
    1. Poll vendor memory (CUDA: NVML with CUDA fallback; AMD: HIP free memory);
       skip a GPU with free memory < 1.5x required
    2. If memory came from NVML, skip if other_procs > 0 AND compute > 90%
    3. Try:
         activate selected GPU     # Use the selected vendor
         <process all batches>     # Run fitting kernel
         reclaim vendor pool       # Return cached memory
         gpu_succeeded = true
    4. Catch:
         clean up GPU resources    # in its own try; a failure only warns
         if an out-of-memory error and the batch cap > 1:
             halve the batch cap and loop back to step 1 at once
         else if a resource error (out of memory at one ROI, context creation):
             if the third one-ROI out-of-memory failure in a row, each after a poll that
             returned at once:     # permanent, even with no timeout
                 :gpu rethrows; :auto warns once and uses the CPU
             if the poll returned at once: pause 0.5 s (bounded by the deadline)
             loop back to step 1   # Re-poll memory for next available GPU
         otherwise:                # a deterministic error, such as a compile error
             :gpu rethrows at once; :auto warns once and falls back to the CPU at once
```

After the loop: `:auto` falls back to CPU, `:gpu` errors; the message names the batch
size of the last failure. `GaussMLEFitInfo.batch_size` and `n_batches` report the batch
cap that ran.

Waiting helps only while another process holds the memory. The poll compares the request
(the batch plus the PSF table, with the 1.5x margin) with each device's free memory, which
never reaches its total because the driver and contexts hold some. A device cannot satisfy
the request when its total memory is below it, or when it is idle (NVML lists no other
compute process) and its free memory is below it. When no visible device can, the poll
reports that at once instead of waiting: the loop halves the batch and polls again, and for
one ROI `:gpu` throws an error naming the request with margin and the largest free memory
of an idle device, while `:auto` warns once and uses the CPU. Where the process list is
unavailable (the CUDA fallback path, for example the DGX Spark GB10, and ROCm under WSL)
only a total below the request is final and the wait continues otherwise. Before the loop,
the same holds for one ROI plus the PSF table against every device's total memory.
A Ctrl-C (`InterruptException`) anywhere on the GPU path is rethrown, never counted as a
GPU fault and never followed by a CPU run.

Cleanup after a failure (CUDA context release, AMD synchronize and reclaim) can itself
throw on a poisoned context, for example after a sticky fault such as an illegal address.
That failure is logged as a warning and never replaces the original error, which `:gpu`
rethrows and `:auto` handles as above. The same holds for freeing a batch's device arrays
and for the reclaim after a successful fit: a failure there only warns, and the results already
on the host stand.

### Three Failure Modes

The loop handles three distinct GPU failure scenarios:

1. **No free memory** - Memory polling waits with jittered backoff (0.5s intervals). All GPUs are scanned each tick; whichever frees up first is used.

2. **TOCTOU context creation race** - Memory looks sufficient, but activating the GPU
   fails because another process acquired it. Resources are cleaned up and memory is
   re-polled.

3. **Runtime OOM** - GPU allocation fails mid-batch. Resources are cleaned up, the
   batch cap is halved, and all batches restart at once with the smaller cap. An
   out-of-memory error at a one-ROI batch goes back to the poll after a 0.5 s pause. Three
   of them in a row, each after a poll that returned at once (the device was reported
   available without waiting), are permanent: `:gpu` rethrows and `:auto` warns and uses
   the CPU, even at `gpu_timeout = Inf`, because waiting does not clear a limit below one
   ROI plus the PSF table. A poll that had to wait resets that count. Any other resource
   failure (context creation, a device-unavailable error) retries until the timeout, with
   the same 0.5 s pause when its poll returned at once, so it never spins. The retry loop
   logs one warning per batch size.

Any other error is not retried, since waiting cannot clear it. `fit(::ROIBatch)` also
checks on the host, before any launch, that every ROI of an sCMOS batch lies on the sensor
and throws `ArgumentError` otherwise.

### NVML Contention Detection

On CUDA, memory polling prefers NVIDIA Management Library (NVML) queries without
creating CUDA contexts. If NVML reports `NVML_ERROR_NOT_SUPPORTED`, polling uses
`CUDA.free_memory()` on that device, which may create a context. Other errors from
NVML memory queries or NVML device lookups propagate for `:gpu`; `:auto` warns and
falls back to CPU. A failed process or utilization query counts as not contended.

Contention checks apply only when memory came from NVML. A GPU with free memory below 1.5x required is skipped before the contention check. A GPU is considered **contended** when:

- Other processes are present (`compute_processes > 0` excluding own PID), AND
- Compute utilization > 90%

If other processes are present but memory is sufficient and compute utilization is at most 90%, the GPU is still selected.

### CUDA Context Lifecycle

**On failure:** when the context could not be created, `_release_gpu_context()` makes a best effort to release this process's reference to the device's primary context by calling `cuDevicePrimaryCtxRelease`, so its reservation cannot block other processes; `CUDA.reclaim()` is not called then, because it requires an active context and would either hang or silently re-create the released context. A live context is kept: releasing it under CUDA.jl makes every later call in the process fail with `CONTEXT_IS_DESTROYED`, so a retry with a smaller batch could not run. Instead the failed attempt's arrays are collected (`GC.gc(true)`) and the pool's memory is returned (`CUDA.reclaim()`).

**On success:** the fit frees each batch's device arrays as soon as the batch's results are on the host, and the variance map and the device copy of a PSF table after the last batch. It then trims CUDA.jl's memory pool, which returns the pooled memory to the OS. Without this, NVML reports the memory as used even though no GPU arrays exist, blocking other processes waiting for GPU availability. The fit runs no garbage collection of its own: with CUDA.jl 6, `CUDA.reclaim()` runs a full collection first (tens of milliseconds per fit call, more in a process with a large heap), so the fit runs the other steps of that reclaim itself: it waits for the frees, releases the frees CUDA.jl defers (on a GPU without stream-ordered frees, and for memory used on the per-thread stream, for a caller that fits inside `CUDA.stream!(CUDA.per_thread_stream())`), and trims the pool. The trim step is internal to CUDA.jl; on a CUDA.jl 6 release that lacks it, the fit runs the full `CUDA.reclaim(CUDA.RECLAIM_GC)`, with its collection, only when the pool holds more than 256 MiB it does not use. A graph capture in progress on another task skips the trim, as it skips CUDA.jl's own reclaim. CUDA.jl's own collection under memory pressure can still run while the fit synchronizes, in a process that holds most of the GPU's memory. With CUDA.jl 5.11, a fit inside `CUDA.stream!(CUDA.per_thread_stream())` crashes CUDA.jl's synchronization worker (with earlier GaussMLE releases too); fit on the per-thread stream only with CUDA.jl 6. With CUDA.jl 5, `CUDA.reclaim()` is the trim, as before.

### Multi-GPU Support

Memory polling scans all visible devices of the selected vendor each iteration. The first
GPU with sufficient free memory and, when NVML is used, low contention is selected.

CUDA polling sees only the GPUs exposed by `CUDA_VISIBLE_DEVICES` and reads each GPU's
NVML data by UUID, so a restricted process reads the right GPU.

## Batch Processing

For datasets larger than GPU memory, GaussMLE automatically batches the data:

```julia
# Configure batch size (default: 10,000 ROIs per batch)
fitter = GaussMLEConfig(
    backend = :gpu,
    batch_size = 5000  # Process 5000 ROIs at a time
)

# Large dataset - automatically batched
smld, info = fit(large_data, fitter)
println("Processed in $(info.n_batches) batches of $(info.batch_size)")
```

Tune batch size based on:
- Available GPU memory (larger batches = more memory)
- ROI size (larger ROIs need smaller batches)
- Number of parameters (more params = more memory per ROI)

## Performance

### Benchmarking Your Hardware

Run `GROUP=GPU julia --project -e 'using Pkg; Pkg.test()'` locally to benchmark your hardware.
The performance benchmark covers the four Gaussian models with both cameras on CPU and
GPU, reporting fits/second and MLE optimality (std/CRLB ratio). A paired spline and
`AstigmaticXYZNB` benchmark uses identical 10,000-ROI stacks at box sizes 13 and 15, with
ideal and sCMOS cameras, and reports CPU/GPU throughput plus the spline/Gaussian ratio.
The GPU group also checks spline CPU/GPU agreement and GPU bias/CRLB in each 0.1 µm z
band. Independent spline Monte Carlo validation remains in the Long group on CPU.

`SplinePSFModel` fits each ROI from several z starts by default (six for a ±1 µm
`z_range`, and one more from an end of the range for a fit near that end), so a spline fit
costs several Levenberg-Marquardt fits; `starts = 1` fits from the scan start alone.
`AstigmaticXYZNB` fits each ROI twice, the second time from the mirrored z. On 16 threads of
an AMD Ryzen 9 5950X and on an NVIDIA RTX 4090, 10,000 simulated ROIs of 15 px (3,000
photons, z within ±0.5 µm), fitted with a spline of an astigmatic Gaussian PSF and
`z_range = (-1, 1)`, ran at 45,000 fits/s on the CPU and 650,000 on the GPU with
`starts = 1`, and at 5,800 and 130,000 fits/s with the default starts (7.7 and about 5 times
the time), against 33,000 and 320,000 fits/s for `AstigmaticXYZNB` with the same widths
(focal offset 0.25 µm). On an 8-thread CPU, the second start of `AstigmaticXYZNB` cost 3.5
times the time of one start with that strong astigmatism and 2.1 times with a focal offset
of 0.05 µm.

GPU throughput scales with batch size and varies significantly by GPU model. Typical speedups range from 100-200x over single-threaded CPU for large batches.

### When to Use GPU

**GPU is beneficial for:**
- Large datasets (>10,000 fits)
- Batch processing of multiple files
- Real-time analysis requirements

**CPU may be better for:**
- Small datasets (<1,000 fits)
- Systems without capable GPUs
- Debugging and development

### Performance Tips

1. **Use Float32** - Native GPU type, sufficient precision for localization
2. **Fixed sigma** - `GaussianXYNB` is ~20% faster than variable-sigma models
3. **Warm-up** - First GPU call includes kernel compilation overhead
4. **Appropriate batch size** - Too small has transfer overhead, too large may OOM

## Result Consistency

The same unified kernel runs on every device via KernelAbstractions.jl. The fit's
accept/reject decisions and its stop test branch on Float32 values near the maximum, so two
devices can end a fit at slightly different points within the stop tolerance. Results
therefore agree to what the stop rule allows, not to rounding: each fit stops within about
0.014 CRLB of the maximum of its quadratic model, so two fits of one ROI can end a few
hundredths of a CRLB apart.

- KernelAbstractions version: CPU results under KernelAbstractions 0.9 and 0.10 (POCL
  computes `log`, `pow` and `sqrt` with OpenCL builtins) differed by at most 0.056 CRLB, in
  the astigmatic model's z at 300 photons (12 of its 18,000 fits beyond 0.02 CRLB), and the
  2D models by at most 0.014 CRLB, on simulated data at this release: 3,000 ROIs per
  condition, the four Gaussian models, 300, 5,000 and 100,000 photons at background 10,
  both cameras.
- CPU and GPU: the same holds; the GPU tests check the agreement on each GPU. At a few
  hundred photons, where the likelihood can have more than one maximum, a few fits in
  50,000 end in different maxima.

## Troubleshooting

### CUDA Not Available

```julia
using CUDA
CUDA.functional()  # Should return true
```

If false: check NVIDIA driver installation, GPU hardware, CUDA.jl configuration.

### AMD Not Available

```julia
using AMDGPU
AMDGPU.functional()  # Should return true
```

Load AMDGPU before `fit` and check the ROCm installation if this returns false. Under
WSL2 with AMDGPU 2.12 or newer, select the installed ROCm with
`AMDGPU.set_rocm_version!(local_rocm = true)` and restart Julia (see AMD GPUs above).

### Out of Memory

```julia
# Reduce batch size
fitter = GaussMLEConfig(backend = :gpu, batch_size = 2000)

# Or use auto mode for automatic CPU fallback
fitter = GaussMLEConfig(backend = :auto, auto_timeout = 5.0)
```

### Multi-Process Contention

If parallel scripts deadlock waiting for GPU:
- Ensure all scripts use `backend = :auto` (not `:gpu`) for graceful fallback
- Set reasonable `auto_timeout` values (default 5 min is usually sufficient)
- On CUDA, check `nvidia-smi` for zombie processes holding GPU memory

## Architecture

### Unified Kernel Design

GaussMLE uses KernelAbstractions.jl for portable GPU/CPU code:

```julia
@kernel function unified_gaussian_mle_kernel!(...)
    # Same code runs on CPU and GPU
end
```

With KernelAbstractions 0.10, the CPU backend compiles kernels through POCL, an OpenCL
runtime. The first two CPU fits of each PSF model in a session take seconds longer for
compilation (on one workstation with KernelAbstractions 0.10.7, about 4.5 s together for
`GaussianXYNBS`, which the package precompiles, and 6 s for `GaussianXYNB`); later fits
reuse the compiled kernel. With KernelAbstractions 0.9,
which environments with Reactant resolve, the CPU backend is KernelAbstractions' native
one and needs no POCL.
The CPU path uses work-groups of 64 fits.

### Data Flow

1. **Input**: ROI data on CPU (Float32)
2. **Transfer**: Copy batch to GPU memory
3. **Compute**: Run fitting kernel
4. **Transfer**: Copy results back to CPU
5. **Repeat**: Next batch (steps 2-4)
6. **Free and reclaim**: Free each batch's device arrays, then return the GPU memory pool to the OS after all batches succeed
7. **Output**: BasicSMLD with fitted parameters
