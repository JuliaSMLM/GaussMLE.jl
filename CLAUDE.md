# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Testing
```bash
# Core group (what GitHub CI runs)
julia --project -e 'using Pkg; Pkg.test()'

# One or more groups: Core, QA, GPU, Long
GROUP=QA julia --project -e 'using Pkg; Pkg.test()'
GROUP=GPU,Long julia --project -e 'using Pkg; Pkg.test()'

# Every group this machine can run (GPU needs functional CUDA or AMDGPU in its group env)
GROUP=Everything julia --project -e 'using Pkg; Pkg.test()'
```

Groups are declared in `test/test_groups.toml` (lab standard, admiral decision 0008).

### Documentation
```bash
# Build documentation
julia --project=docs docs/make.jl

# Serve documentation locally
julia --project=docs -e 'using LiveServer; serve(dir="docs/build")'
```

### Examples
```bash
# Run example scripts
julia --project examples/basic_fitting.jl
julia --project examples/scmos_camera.jl
julia --project examples/gpu_acceleration.jl
julia --project examples/astigmatic_3d.jl
```

These four short scripts use the repository's active environment and the current API:
`smld, info = fit(data, fitter)`, with `backend` selecting CPU or GPU. The sCMOS
example fits an `ROIBatch` with a calibrated camera. The GPU example compares backends
when CUDA or AMDGPU is functional; otherwise it reports that the comparison is unavailable.

## Architecture

### Core Implementation

The package uses a unified kernel approach via KernelAbstractions.jl:
- Single implementation works on both CPU and GPU via `@kernel` macro
- Immutable StaticArrays (SVector/SMatrix) for allocation-free CPU and GPU kernels
- Custom GPU-compatible linear algebra (Cholesky decomposition and inverse)
- **Optimization (`_optimize`)**: Levenberg-Marquardt on the full Fisher matrix
  (`_lm_fit`) for every model; the Gaussian models stop once converged, `SplinePSFModel`
  runs several z starts
- **Full Fisher Information Matrix for CRLB** (symmetric, requires full matrix inverse)
- Spline pixel-integral tables are built on the host and adapted once per backend attempt;
  CPU (POCL under KernelAbstractions 0.10, native under 0.9), CUDA and AMDGPU use one
  kernel, with the point callable removed before launch
- Spline values and analytic first derivatives share one 4 × 4 × 4 gather (`compute_pixel_derivatives` returns `(model, dudt)` for every model: no fit uses second derivatives);
  rectangular pixels use each axis's spacing, and non-positive values have zero derivatives
- Spline initialization and z scanning use immutable `SVector` parameters; the scan gathers
  values only. Coefficients typically occupy 5 to 10 MiB for a PSFLearning export

### Data Types and Conventions

#### Julia Array Indexing Convention

**CRITICAL**: Julia arrays use **[y, x]** indexing (row, column):
```julia
# Array dimensions for ROI data
data[i, j, roi_idx]  # i = y coordinate (row), j = x coordinate (column)

# Variance maps from camera
variance_map[y, x]   # First index is y (row), second is x (column)

# When looping over pixels in kernel
for j in 1:box_size    # j is x (column)
    for i in 1:box_size  # i is y (row)
        pixel_value = data[i, j, roi_idx]
    end
end
```

This is standard Julia column-major indexing where the **first dimension varies fastest** in memory.

#### SMLMData Types

The package receives two key types from SMLMData.jl:

**1. Camera Models** (from SMLMData.jl):

```julia
# Ideal camera - Poisson noise only
SMLMData.IdealCamera
# No calibration fields needed

# sCMOS camera - Poisson + pixel-dependent readout noise
SMLMData.SCMOSCamera{T}
    offset::Union{T, Matrix{T}}     # Offset (ADU)
    gain::Union{T, Matrix{T}}       # Gain (e⁻/ADU)
    readnoise::Union{T, Matrix{T}}  # Readout noise σ (e⁻)
```

Calibration values can be scalars or `(ny, nx)` matrices, with the same element type
as the pixel size.

**2. ROI Batches** (from SMLMData.jl):

```julia
SMLMData.ROIBatch{T}
    data::Array{T,3}              # (box_size, box_size, n_rois) - ROI pixels
    x_corners::Vector{Int32}      # X (column) position of each ROI on full sensor
    y_corners::Vector{Int32}      # Y (row) position of each ROI on full sensor
    frame_indices::Vector{Int32}  # Frame number for each ROI
    camera::AbstractCamera        # Camera model (IdealCamera or SCMOSCamera)
    # x_corners[i], y_corners[i] = 1-based camera coordinates of ROI top-left
```

#### Variance Map Flow: Camera → ROIBatch → Kernel

**Complete data flow for sCMOS fitting:**

```julia
# 1. User creates camera with calibration
nx, ny = 512, 512
camera = SMLMData.SCMOSCamera(nx, ny, 0.1f0, readnoise; offset=offset, gain=gain)
# readnoise is σ in electrons

# 2. ROIBatch created with camera and corner positions
batch = ROIBatch(data, x_corners, y_corners, frame_indices, camera)
# x_corners[i], y_corners[i] = camera position for each ROI (1-based)

# 3. fit() extracts variance map from camera
variance = camera.readnoise .^ 2  # Convert σ → σ² (variance in e⁻²)
variance_map = variance isa Real ? fill(variance, ny, nx) : variance
# variance_map is same size as full camera sensor

# 4. Kernel receives variance_map and separate corner vectors
kernel(..., variance_map, x_corners, y_corners, ...)

# 5. Kernel indexes variance map at camera coordinates
for j in 1:box_size  # x within ROI
    for i in 1:box_size  # y within ROI
        # Map ROI pixel to camera coordinates (1-based)
        camera_y = i + y_corners[roi_idx] - 1
        camera_x = j + x_corners[roi_idx] - 1

        # Index variance map at camera position
        variance = variance_map[camera_y, camera_x]
    end
end
```

**Why corners are needed**: Each ROI is extracted from a specific position on the full camera sensor. The variance map is calibrated for the entire sensor, so we must index it at the correct absolute position, not the ROI-relative position.

#### IdealCamera vs SCMOSCamera

The two camera models have **fundamentally different data flows**:

| Aspect | IdealCamera | SCMOSCamera |
|--------|-------------|-------------|
| **Noise model** | Poisson only | Poisson + pixel readout noise |
| **Calibration** | None | offset, gain, readnoise maps |
| **Variance map** | Not used | Required (readnoise²) |
| **Corners** | Required for output coordinates | Required for output coordinates and variance-map lookup |
| **Data units** | Photoelectrons | ADU, converted to electrons by `fit` |
| **Fit objective** | Poisson log-likelihood | Poisson-shifted: `(data+v) log(model+v) - (model+v)`, `v` = readnoise² |
| **Gradient weight** | `(data-model)/model` | `(data-model)/total_var` |
| **p-value statistic** | Pearson `Σ (data-model)²/model` against χ²(df) | Pearson `Σ (data-model)²/total_var` against χ²(df) |
| **Kernel indexing** | `data[i,j]` only | `data[i,j]` and `variance_map[cam_y, cam_x]` |

**Key implementation difference**:
- IdealCamera: Noise variance = model value (Poisson)
- SCMOSCamera: Noise variance = model + readnoise²[y,x] (pixel-dependent)

#### Kernel Indexing (1-Based Julia Convention)

**In unified_kernel.jl, all indexing is 1-based:**

```julia
# For IdealCamera (corners used for output coordinates, not noise lookup)
for j in 1:box_size    # x: 1, 2, ..., box_size
    for i in 1:box_size  # y: 1, 2, ..., box_size
        pixel_data = data[i, j, roi_idx]
        # i and j are ROI-relative, 1-based
    end
end

# For SCMOSCamera (corners required)
corner_x = x_corners[roi_idx]  # 1-based camera X position of ROI top-left
corner_y = y_corners[roi_idx]  # 1-based camera Y position of ROI top-left

for j in 1:box_size    # x within ROI
    for i in 1:box_size  # y within ROI
        # ROI pixel data
        pixel_data = data[i, j, roi_idx]

        # Map to camera coordinates (1-based)
        camera_y = i + corner_y - 1  # -1 because corner is 1-based
        camera_x = j + corner_x - 1

        # Variance at this camera position
        variance = variance_map[camera_y, camera_x]
    end
end
```

**Why the -1**: `corners` are 1-based (Julia convention). ROI pixel (1,1) corresponds to camera pixel at `corner`, so we subtract 1 before adding the offset.

### Critical Implementation Details

#### Optimization and Fisher Information
The kernel uses the Fisher matrix for both optimization and uncertainty estimation:

1. **Optimization: Levenberg-Marquardt (`_lm_fit`) on the full Fisher matrix, every model**
   - One pixel pass per iteration at the trial point: objective (`_fit_objective`, read-noise
     variance from `_readout_variance`, zero for IdealCamera), gradient
     `g = Σ dudt (d - μ)/var` and Fisher `F = Σ dudt dudt'/var`; no second derivatives
   - Step: `(F_acc + λ diag F_acc) Δ = g_acc` (Fisher scoring: F is the expected curvature),
     the whole step scaled to `max_step` (`@noinline _trial_step`, which skips non-finite
     components) and bounded; factorizations in the `@noinline` `_lm_solve` and
     `_newton_gain` (POCL speed)
   - A parameter on a bound whose gradient points out of the box, or one fixed by equal
     bounds whatever its gradient, is held (identity row and column via `_hold_rows`, zero
     gradient) while the rest take the step
   - A pixel with counts where the model expects exactly 0 (a Gaussian's Float32 tail on a
     background of 0) gets an expected count of 1e-6 (`_pixel_variance`), in the objective,
     the gradient, the Fisher matrix and the Pearson statistic; skipped, it would neither
     lift the background nor lower the p-value. Every start has a background of at least
     0.01: from exactly 0 the step is 0
   - `_fit_objective` takes the limit `-(mu + v)` when data + read-noise variance is 0
     (else 0 * log(0) = NaN with a zero background) and returns -Inf where `mu + v < 0`
     (never a log of a negative number, which throws on the CPU); variance maps are checked
     finite and non-negative on the host (`_validate_variance_values`), and photon and
     background lower bounds must be at least 0 (`_validate_constraints`); bounds in reverse
     order or NaN, and a step limit that is not positive on a parameter not held fixed, are
     refused by name (`_validate_bounds`, before a spline model cuts z to its range)
   - Default photon and background steps are uncapped (`Inf32` in `default_constraints`)
   - `iterations` caps the pixel passes of each start, the last only evaluating, so a start
     takes at most `iterations - 1` steps; default `_default_iterations` 100;
     `_lm_fit` returns `(θ_acc, obj_acc, passes, stopped)`, and `_optimize` returns
     `(θ, converged)`
   - One schedule for every model (`gain_tol = _LM_GAIN_TOL = 1e-4`, an optional last
     argument of `_lm_fit` that tests lower for a fit that runs on): stop after an accepted
     pass whose predicted gain `g' F⁻¹ g / 2` over the free parameters (undamped `F_acc`) is
     below 1e-4, i.e. within 0.014 CRLB of the maximum of the quadratic model with curvature
     F (measured within 0.1 CRLB of the likelihood's own maximum on simulated ROIs); λ by
     Nielsen's rule from the gain ratio ρ on accepted passes (λ·max(1/3, 1 − (2ρ − 1)³),
     ν = 2) and λ·ν, ν·2 on rejected ones; a trial is kept on a positive gain, the trapezoid
     `(g_acc + g)' s / 2` when the objective change is within 10× its Float32 rounding (its
     sign decides: added to `obj_acc` it rounds away for a mismatched bright fit, |obj| ~
     1e4 to 1e5); a non-finite objective is rejected; a trial that rounds to `θ_acc` with λ
     at its 1e7 cap ends the fit (a fixed point: every later pass makes the same trial); a
     fit that ends without the stop test gets `converged = false`, which the kernel writes
     to its `converged` output (`UInt8`, after `chi2`) and `GaussMLEFitInfo.n_converged`
     counts; its uncertainties stay the CRLB
   - Several starts, keeping the strictly higher objective (the earlier start on a tie) and
     that start's `converged`: `_optimize(::AstigmaticXYZNB)` fits again from the first
     fit's end point with z negated (the mirror-z maximum of weak astigmatism);
     `_optimize(::SplinePSFModel)` fits from the scan start and then from `starts - 1` fixed
     z starts (`_spline_start_z`; x, y, N, bg from the scan start; default count
     `_default_spline_starts`, one fixed start per 0.4 µm over the central 80 % of
     `z_range`), then, with at least one fixed start, once more from the nearer end of
     `z_range` when the best fit so far lies within 0.3 R of it (`_end_start`, R the range's
     width; the fixed starts reach only to 0.1 R from each end, and a focus near an end
     leaves the emitters between it and that end without a start on their side of focus);
     the end start's fit is kept only by `_end_start_wins(obj, obj_best, n)`: its Float32
     objective (the one every start compares) above the best by more than
     `_END_START_MARGIN` = 0.5 in log-likelihood (a likelihood ratio of e^0.5, the drop that
     bounds a 68 % likelihood interval of one parameter) plus `(n - 1) u (|obj| + |obj_best|)`,
     the bound of the rounding of two Float32 sums of n pixel terms (u = eps/2; every
     deviance term is at most 0 where data + read-noise variance ≥ 0; n = box² for
     SplinePSFModel, 2 box² for the joint model).
     It starts on the z bound, and a win on a tie or on rounding would put an interior fit on
     the bound (`Inf` σ). The bound is at most 0.014 up to 21 × 21 pixels; at 129 × 129 a
     ROI of alike pixels rounded by 1.69 and, without it, kept an end start 0.05 lower in
     log-likelihood. Not in the bound: a term's own rounding, about 1 at a hot pixel of
     18,000 counts on an expected 20 (a fit its p-value rejects). A non-finite best gives way;
     a non-finite end start never wins. Both `_optimize` methods use it.
     One `_lm_fit` call site per spline `_optimize` (the astigmatic one has two).
     `starts = 1` is the scan start alone

2. **Uncertainty (CRLB)**: Requires full Fisher Information Matrix
   - Full symmetric matrix needed for proper uncertainties
   - `_invert_fisher` inverts the Jacobi-scaled matrix (`G = D F D`, `d_k = 1/sqrt(F_kk)`)
     and returns `D G⁻¹ D`, with no added regularization: an absolute one swamps the
     photon entry `F_NN ~ 1/N` against `F_xx ~ N` and collapses `σ_photons` for bright
     emitters. G is factored by Cholesky only (`static_cholesky_decomposition` with a
     tolerance): a pivot at or below `n_pixels * eps(T)` (`n_pixels = box_size^2`, passed
     from the kernel) means F is singular to working precision. The Float32 accumulation
     over the box's pixels perturbs the entries of G by about that much, so a smaller
     pivot of a real matrix cannot be told from an exactly singular one (a tolerance of
     `N * eps(T)` passes a simulated ROI, which then reports σ_x = 40 nm). There is no LU
     fallback, because F is positive semidefinite by construction and LU there only turns
     rounding into a number. Failed inversion: a `F_kk` that is not positive and finite, a failed Cholesky, or an inverse
     diagonal entry that is not positive and finite (no `max(0, ...)` on a variance).
     Failed means every uncertainty is `Inf` and covariances are zero
   - After the kernel, on the host (`_mark_pinned_fits!`, CPU and GPU alike), a fit whose
     x or y (and z for AstigmaticXYZNB and SplinePSFModel) ended exactly on a lower or
     upper bound of the constraints the kernel used did not localize an emitter inside the
     allowed region: its uncertainties are `Inf` and covariances zero too; parameters
     and p-value are unchanged. The same holds for the photon count (the first of
     `_photon_background_indices`; an empty ROI ends at 1 photon) and a fitted width
     (`_width_indices`: GaussianXYNBS, GaussianXYNBSXSY) on its bound, and for a spline fit
     that pixels beyond its table can have shifted by more than `_CUT_OFF_LIMIT` = 0.5 of its
     uncertainty (`_mark_uncovered_fits!`, one method per spline model; `_cut_off_shift` is
     the bound sqrt(Σ m²/V), m the counts missing from the model). A parameter the
     caller holds fixed (`lower == upper`) is not a bound hit
   - A parameter held fixed is known: the kernel replaces its row and column of the Fisher
     matrix by the identity's (`_hold_rows`) before the inversion and reports 0 for it, and
     `_n_fitted` leaves it out of the p-value's degrees of freedom
   - Off-diagonal correlations matter for CRLB

**SIGN CONVENTION** (unified_kernel.jl): the gradient is of the log-likelihood (ascent), and
the step solves `(F + λ diag F) Δ = +g` with `θ_new = θ + Δ`:

```julia
g  += dudt * ((d - model) / var)          # ascent gradient
F  += (dudt * dudt') * (1 / var)          # Fisher = E[-∇²L], positive semidefinite
```

Poisson Fisher = E[-∇²L] (only 1st derivatives); sCMOS uses `var = model + readnoise²` in
the same outer-product accumulation, which is also the Poisson-shifted objective's Fisher.

#### Custom Linear Algebra

GPU kernels cannot use standard library matrix operations, so custom implementations are provided:

- `static_cholesky_decomposition(A, tol = zero(T))` - Cholesky (symmetric positive
  definite); a pivot at or below `tol` fails
- `static_cholesky_inverse` - Invert via Cholesky factors

All accept immutable `SMatrix` values and return `(ok::Bool, result)` without mutation.
The Levenberg-Marquardt step and its convergence check call the decomposition without a
tolerance (a positive pivot passes, a NaN pivot is not caught there); the inverse helper has no
tolerance check. The Fisher matrix goes through `_invert_fisher(F, n_pixels)`, which scales
it to a unit diagonal first and factors it with tolerance `n_pixels * eps(T)`; a NaN pivot
ends as a failed inversion through the check on the inverse diagonal.

#### Pixels That Are Not Square

`_model_for_camera` calls `to_pixel_units(model, px)` when the camera's two pixel sizes agree
to 1e-4 and `to_pixel_units(model, px_x, px_y)` otherwise. There GaussianXYNB and
GaussianXYNBS become the internal `GaussianXYNBRect` and `GaussianXYNBSRect`, evaluated as
GaussianXYNBSXSY with one width per axis; the fitted width of GaussianXYNBS (start, limits,
result) is in x pixels.

#### Astigmatic Model Unit Convention

The astigmatic model uses **mixed units** (matching SMITE convention):
- **x, y**: pixels internally, converted to microns for output
- **z**: microns throughout (axial position is physical, not pixel-based)
- **σx₀, σy₀**: microns (converted to pixels internally)
- **γ, d**: microns (NOT converted - z-related parameters stay physical)

This means in `to_pixel_units(::AstigmaticXYZNB)`:
```julia
σx₀ / pixel_size  # Convert lateral width to pixels
σy₀ / pixel_size  # Convert lateral width to pixels
γ                  # Keep in microns (z is physical)
d                  # Keep in microns (z is physical)
```

The math is dimensionally consistent:
- `z - γ` → microns - microns = microns
- `(z - γ) / d` → dimensionless
- `dσ/dz` → pixels/micron
- `du/dz` → photons/micron
- CRLB[z] → microns

### Source Structure

- `src/unified_kernel.jl` - Main fitting kernel with custom linear algebra
- `src/interface.jl` - High-level `fit()` API and `GaussMLEConfig` type
- `src/psf_models.jl` - PSF model definitions (Gaussian, Astigmatic)
- `src/psf_derivatives.jl` - PSF derivative computations
- `src/camera_models.jl` - sCMOS calibration helpers (ADU to electrons). A pixel whose gain is
  not finite and positive, whose offset is not finite, whose `qe` in a map is not finite and
  positive, or whose read noise in a map is infinite, is left out of the fit on the host
  (`_mask_uncalibrated!` in `src/interface.jl`: variance 1e10, the count of its neighbors for the
  start, one degree of freedom less), for one and for two images
- `src/devices.jl` - GPU detection and memory queries, GPU vendor interface; `_gpu_workgroup_size` fixes AMD launches at 64 (an unsized AMDGPU launch of a large batch hung on a Radeon 780M), CUDA sizes its own
- `src/emitters.jl` - Emitter types (Emitter2DFitGaussMLE, Emitter2DFitSigma, Emitter2DFitSigmaXY, Emitter3DFitGaussMLE, Emitter3DFitJoint)
- `src/results.jl` - Fit metadata (`GaussMLEFitInfo`)
- `src/precompile.jl` - PrecompileTools workload: a few CPU fits per model and camera (never a GPU context; skipped where KernelAbstractions 0.10's POCL is unavailable)
- `src/roi_batch.jl` - Localization results and emitter/SMLD conversion
- `src/simulator.jl` - Data generation for testing
- `src/constraints.jl` - Parameter constraints system
- `src/gausslib/` - Gaussian math helpers used by CPU and GPU kernels
- `src/spline_psf.jl` - `SplinePSFModel`: tabulated 3D PSF (moved from PSFLearning), host
  construction, backend adaptation, analytic derivatives, and the multi-start fit
  (`starts` field) on CPU and GPU
- `src/joint_spline_psf.jl` - `JointSplinePSFModel`: one emitter in two images (a view per
  channel of a MicroscopePSFs `MultiChannelPSF`); its kernel methods (`_lm_pass`,
  `_final_pass`, `_fit_start`, `_optimize`) loop over both views' pixels
- `src/joint_fit.jl` - `fit((batch1, batch2), fitter)` and the `Emitter3DFitJoint` conversion
- `ext/GaussMLEMicroscopePSFsExt.jl` - `SplinePSFModel(::MicroscopePSFs.SplinePSF; ...)`
  constructor, with the `starts` keyword, the `PlanePSF` method and
  `JointSplinePSFModel(::MultiChannelPSF; ...)` (weak dependency)

### SMLMData Ecosystem Integration

**Returns SMLMData.BasicSMLD** with model-specific emitter types:
- `GaussianXYNB` → `GaussMLE.Emitter2DFitGaussMLE`
- `GaussianXYNBS` → `GaussMLE.Emitter2DFitSigma` (custom, includes σ)
- `GaussianXYNBSXSY` → `GaussMLE.Emitter2DFitSigmaXY` (custom, includes σx/σy)
- `AstigmaticXYZNB` → `GaussMLE.Emitter3DFitGaussMLE`
- `SplinePSFModel` → `GaussMLE.Emitter3DFitGaussMLE`
- `JointSplinePSFModel` → `GaussMLE.Emitter3DFitJoint` (`Emitter3DFitGaussMLE`'s fields, then
  `bg2`, `σ_bg2`)

All emitter types subtype `SMLMData.AbstractEmitter` for ecosystem compatibility.

### Testing Philosophy

See `test/CLAUDE.md` for detailed testing guidelines. Key points:
- Lab test layout: `test/runtests.jl` is the lab template (never edit it); groups are
  Core (`test/*.jl`), QA (`test/qa/`), GPU (`test/gpu/`), Long (`test/long/`)
- **No @test_skip**: Failing tests indicate real problems
- Each test file runs in its own module and carries its own `using` statements
- The performance benchmark is part of the GPU group; GitHub CI runs only Core and QA

### Two-Image Fits (JointSplinePSFModel)

The kernel runner takes one ROI per fit (data `(box, box, n)`, corner vectors, one variance
map) or two (data `(box, box, 2, n)`, corners `(2, n)`, a variance map per image); the
kernel's `_fit_roi`/`_fit_corner` hand a fit either one ROI and corner or a tuple of two.
The LM loop (`_lm_fit`) is shared: its pixel pass (`_lm_pass`) and the CRLB/Pearson pass
(`_final_pass`) dispatch on the model. View 2's position is `A_px (x, y) + o` in its ROI
pixels, `A_px` and `t_px` the registration in camera pixels (set by `_model_for_cameras`
from each camera's pixel size and first pixel edge) and `o` from the two corners. Keep the
joint kernel to one copy of the pixel code (one loop over both views, one `_lm_fit` call
site): inlining it once per view made the POCL compile under `--check-bounds=yes` 143 s
instead of 15 s. Each view's pixel loop is a `@noinline` call (`_view_lm_pass`,
`_view_final_pass`); inlined into the loop over views, the POCL kernel ran the pass about
6 times slower (the same effect as for `_lm_solve` and `_trial_step`).

### Reference Implementation

Original MATLAB/CUDA implementation: https://github.com/LidkeLab/smite/tree/main/MATLAB/source/cuda
