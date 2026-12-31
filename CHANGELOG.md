# Changelog

All notable changes to GaussMLE.jl are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 1.0, a release that raises
the last number (0.4.Z) is non-breaking; one that raises the middle number (0.Y.0) may break.
Releases before this file are described on the GitHub releases page.

## [Unreleased]

### Fixed

- A PSF model takes any real numbers. `GaussianXYNB(0.13)` could be built but not fitted: `fit`
  stopped with a `MethodError` from inside the package, and only `GaussianXYNB(0.13f0)` worked.
  The same held for the other Gaussian models and `AstigmaticXYZNB` with a type other than
  `Float32`. `AstigmaticXYZNB(...)` no longer needs the type in braces, and `generate_roi_batch`
  takes a width given in whole numbers.

## [0.5.0] - 2026-12-25

### Changed: what existing settings and outputs mean

The way `fit` is called is unchanged (apart from the `device` keyword, removed below), but
these settings and outputs change their meaning or default, and the fitted values,
uncertainties and p-values of every model change.

- **Gaussian models fitted to convergence.** The four Gaussian models use Levenberg-Marquardt
  on the full Fisher matrix (Fisher scoring) in place of 20 diagonal Newton-Raphson steps
  capped at 100 photons and 2 background photons per step, which stopped short of the
  maximum for bright, defocused and low-count emitters. A fit stops once the gain the
  undamped step predicts, g' F^-1 g / 2, is below 1e-4, within 0.014 CRLB of the maximum of
  the quadratic model. The damping follows the ratio of actual to predicted gain (Nielsen's
  rule), a gain too small for the Float32 objective to resolve is taken from the gradients
  (the trapezoid along the step), and the whole step is scaled to its limits.
- **Fitted widths scatter as their uncertainty says.** The 20 steps of 0.4.2 left the widths of
  `GaussianXYNBS` near their start of 1.3 pixels when the background was high, so they
  scattered less than the Cramér-Rao bound allows an unbiased fit. In simulations of a spot 1.7
  pixels wide (1,000 photons, 9-pixel boxes, background 5 to 80 per pixel) the scatter was 0.82
  to 0.92 of the stated uncertainty and the median width 1 to 2 % too small; it is now 1.02 to
  1.11 and within 1 %. The stated uncertainty hardly changed. A cut on fitted widths that was
  tuned on 0.4.2 therefore drops more spots and needs its limit set again.
- `iterations` caps the Levenberg-Marquardt pixel passes of a fit (of each start for
  `AstigmaticXYZNB` and `SplinePSFModel`): `iterations = k` takes at most k - 1 steps and
  `iterations = 1` returns the start (the best of its starts, for those two models), where
  0.4.2 took exactly k steps. Its default is 100;
  a fit stops earlier once converged. `iterations = 20`, the 0.4.2 default that scripts
  and packages often pass explicitly, is now a cap that some fits reach before converging:
  on simulated astigmatic ROIs of 300 photons, 0.6 µm from focus, up to 11 % of the fits need more
  than 20 passes, depending on the calibration and the background. Drop an explicit
  `iterations = 20` and take the default.
- `GaussMLEFitInfo.n_converged` counts the fits that met the convergence test (it equaled
  `n_fits` before). A fit that reaches the cap keeps its CRLB. A model fitted from several
  starts counts as converged when the start it keeps did.
- The default step limits no longer cap photon and background steps, and a user `max_step`
  scales the whole step instead of clamping each component.
- p-values come from the Pearson statistic for both cameras; the IdealCamera p-value used
  the Poisson deviance, which is not chi-squared at low counts.
- A fit whose x, y, z or fitted width ends on a bound, or whose Fisher matrix is singular to
  working precision, reports infinite uncertainties and zero covariances. A width stopped at
  its limit of 5 pixels (or 0.3) came back as an ordinary result with a small uncertainty. So
  does a fit whose photon count ends on its bound: an empty ROI came back as a spot of 100 photons in
  the center of its box, with an uncertainty of 13.5 nm (11 pixels of 0.1 µm).
- A dead pixel of an sCMOS camera is left out of the fit, whatever the image holds there. The
  camera's maps mark it: a gain or a quantum efficiency that is not finite and positive, such as 0
  or `NaN`, or an offset or a read noise that is not finite. 0.4.2 gave only a pixel of infinite
  read noise no weight, and a saturated one still moved the fit through its start. A pixel of zero
  gain counted as a dark one: beside the center of a 1,000-photon spot it moved the position by
  14 nm at a stated uncertainty of 6 nm. A map of the quantum efficiency was not read, so a hot
  pixel marked only there stayed in. A ROI with more than half of its pixels left out has a p-value
  of 0 and infinite uncertainties. A camera with such a gain, offset or read noise as its one
  number is refused; one number for the quantum efficiency has no effect.
- `fit` warns about negative counts with an `IdealCamera`. After a background is subtracted the
  uncertainties are too small (0.71 of the scatter at 300 photons, 5 photons per pixel subtracted
  and 1 left); adding it back before the fit makes them right.
- `fit` and `generate_roi_batch` refuse a camera whose pixels are not evenly spaced; one column
  0.05 µm wider than the others put the positions beyond it 50 nm off.
- `generate_roi_batch` throws an `ArgumentError` for parameters that give a pixel a negative or
  non-finite expected count, which became a count of 0, and for an `n_rois` that differs from the
  number of columns of `true_params`, which was ignored.
- With a parameter held fixed (equal lower and upper bounds), the reported uncertainties of
  the others are smaller, because the fixed value now counts as known: for a spot of 1,000
  photons, 1.3 pixels wide, on a background of 10 with the background fixed, that of the
  photons was 7 % too large in a 13-pixel box, 25 % in a 9-pixel box and 79 % in a 7-pixel
  box with `GaussianXYNBS`, and 3, 9 and 21 % with `GaussianXYNB`. The fixed
  parameter reports an uncertainty of 0, and the p-value no longer counts it as fitted.
- The CRLB is the inverse of the Jacobi-scaled Fisher matrix with no absolute regularizer
  (which made the photon CRLB too small for bright emitters).
- `fit(::Array)` reports each emitter's x and y within its own ROI (microns from the ROI's
  top-left edge). It placed ROI k (k - 1) boxes along x before, where Float32 lost position
  precision after tens of thousands of ROIs.
- `AstigmaticXYZNB` fits each ROI a second time from the first fit's end point with z
  negated and keeps the higher likelihood, at 2 to 3.5 times the fit time. With weak
  astigmatism a single start can stop in the lower, mirrored maximum, z of the wrong sign. A
  fit whose mirrored maximum is the higher one keeps the wrong sign, as in 0.4.2: with a focal
  offset of 0.05 µm, 17 % of simulated emitters of 300 photons 0.3 µm from focus on a background
  of 10, and 7 % at 500 photons (the 3D page has a table).
- Julia 1.10 is no longer supported; the oldest supported Julia is 1.11.
- CUDA must be 5.9 or a later 5.x, or 6.5.1 or a later 6.x (0.4.2 allowed 4 and 5), so an
  environment held to an older CUDA cannot install this release. (6.5.0 does not return
  memory freed outside its pool to the driver when a fit synchronizes.)
- SMLMData must be 0.7.2 or later (0.4.2 allowed 0.7.0): the camera types come from SMLMCore
  from that version on.
- Invalid input fails at once: an sCMOS ROI that reaches beyond the camera's sensor throws
  an `ArgumentError`, and so do a photon or background lower bound below 0 (give 0 instead of
  `-Inf` or a negative number, which 0.4.2 accepted) and a step limit of 0 (to hold a parameter,
  give equal bounds). Under `backend = :gpu` a request that no idle GPU can hold
  errors instead of waiting (even with `gpu_timeout = Inf`), as does a third one-ROI
  out-of-memory failure in a row.
- `GaussMLEFitInfo.memory_per_batch` also counts the covariances, the Pearson statistics,
  the convergence flags and the whole sCMOS variance map (16 MiB more for a 2048 x 2048
  camera).

### Added

- **AMD GPUs.** `backend = :gpu`, and `:auto` when CUDA is not functional, fit on an AMD
  GPU when AMDGPU is loaded (weak dependency, extension `GaussMLEAMDGPUExt`). AMD launches
  use work-groups of 64; CUDA launches are unchanged. Under WSL2, AMDGPU 2.12 needs
  `AMDGPU.set_rocm_version!(local_rocm = true)` to use the installed ROCm (GPU guide).
- **KernelAbstractions 0.10.** The compat range is 0.9.38 to 0.10. Under 0.10 the CPU runs
  the same kernel through POCL (in work-groups of 64); under 0.9 natively.
- **SplinePSFModel**: a tabulated 3D PSF, from any callable or from a MicroscopePSFs PSF
  through a weak-dependency extension, fitted on the CPU and GPU from one table of pixel
  integrals, with rectangular pixels and analytic spline derivatives, by the same
  Levenberg-Marquardt fit (Poisson objective; Poisson-shifted for sCMOS). By default it also
  fits from fixed z starts, one per 0.4 um of the central 80 % of `z_range`, then from the
  nearer end of the range when the best fit lies within 0.3 of the range's width of it, and
  keeps the highest likelihood (the end start's fit only where its log-likelihood is higher
  by more than 0.5 plus the largest rounding error of the two single-precision sums over the
  ROI's pixels). A MicroscopePSFs spline is zero outside its own grid, so its
  `lateral_range` defaults to the largest the grid covers and a larger one is refused, and a
  ROI wider than the model covers is refused. A fit near a ROI's edge that the end of the table
  can have shifted by more than half its uncertainty reports infinite uncertainties. Custom z bounds that
  meet `z_range` in a single z are refused. A MicroscopePSFs `PlanePSF` of a spline keeps the spline's grid with z shifted by
  `-dz`. A `MultiChannelPSF` is refused by `SplinePSFModel`: fit each channel with its own
  model, or two channels at once with `JointSplinePSFModel`.
- **JointSplinePSFModel**: one emitter fitted to two images of the same frame at once
  (two polarization channels, two focal planes), from a two-channel MicroscopePSFs
  `MultiChannelPSF` (MicroscopePSFs 0.5.7 or later). Shared x, y, z and total photons, one
  background per image; the registration, photon split and z offsets of the
  `MultiChannelPSF` are held fixed, and its reference channel's registration must be exactly
  the identity. `fit((batch1, batch2), fitter)` takes one `ROIBatch` per image, each with its
  own camera, `batch1` from the reference channel, and returns a `BasicSMLD` of
  `Emitter3DFitJoint` (the fields of `Emitter3DFitGaussMLE`, then `bg2` and `σ_bg2`) with the
  fit information. The corners enter the fit, so a ROI off its camera, a pair whose first ROI
  maps entirely outside its second, unevenly spaced pixel edges, and counts that are not
  finite after calibration are refused. Pairs
  whose second ROIs are farther from where the registration puts the first than ROIs placed
  on their emitters can be give a warning and are fitted as given, and every pair's offset
  is in `smld.metadata["pair_offsets_px"]`. A fit that the end of a PSF table inside a
  ROI that receives light can have shifted by more than half its uncertainty reports infinite
  uncertainties; a second image with zero transmission takes no part in these checks. One pixel size per
  camera, the mean over the sensor, serves the tables, the registration and the output
  positions. The likelihood, Levenberg-Marquardt fit, stop test, z starts, CRLB and p-value
  are `SplinePSFModel`'s, over both images; CPU, CUDA and AMDGPU.
- Constraints for a different number of parameters than the model has are refused with an
  `ArgumentError` (a `MethodError` before).
- `fit(Array; variance_map)` accepts a box x box or box x box x n map.
- A precompile workload compiles the first CPU fit of `GaussianXYNBS` and `SplinePSFModel`
  for both cameras.

### Fixed

- A GPU fit frees its own device arrays at the end of the call; before, they stayed
  allocated until a later garbage collection. The pool is then trimmed without a collection
  of its own: CUDA.jl 6's `reclaim()` runs a full collection first, about 55 ms per fit call
  (a fit of 1,000 ROIs would take 55 ms; it takes 2 ms), more in a process with a large heap.
  The frees CUDA.jl defers (a GPU without stream-ordered frees, a fit on the per-thread
  stream) are released too.

- A read-noise variance map must be finite and non-negative, and the read noise of a camera's live
  pixels non-negative; `fit` throws an `ArgumentError` where the kernel threw or returned nonsense.
  So must a photon or background lower bound in user constraints be at least 0; a negative one could
  make the fit take the log of a negative number, which threw on the CPU.
- `fit` refuses bounds in `constraints` that are in reverse order or NaN, and a step limit
  that is not positive (unless the parameter is held fixed), with an `ArgumentError` that
  names the parameter and the values. With z bounds in reverse order every fit came back with
  infinite uncertainties; with the photon or background bounds in reverse order, or a
  negative step limit, no fit converged but all had finite uncertainties.
- With a lower bound of 0 on the background, a pixel with counts where a Gaussian's Float32 tail
  is 0 was left out of the fit and of the p-value, and a fit whose edge pixels were all 0 started
  from a background of 0 and stayed there. A 40,000-photon spot with two stray photons, its
  background held at 0, had a p-value of 1. It is 0 now, and a free background rises to fit them.
- `generate_roi_batch` on an sCMOS camera reads its calibration maps as (y, x), as the
  camera and the fit do; before, it took them at swapped coordinates.
- GPU retries: only resource errors are retried; an out-of-memory error halves the batch;
  any other GPU error rethrows under `:gpu` and falls back to the CPU under `:auto`.
- `AstigmaticXYZNB` with a calibration whose width polynomial is negative at some z inside
  the z bounds (a negative `Bx` or `By`): a trial there threw, on CUDA GPUs and on the CPU
  under KernelAbstractions 0.9, and the fit of the whole batch was lost. Such a trial is now
  rejected, and a start there is moved toward z = 0. The Models guide shows how to set the z
  bounds to the calibrated range, which such a calibration needs.
- A ROI with a NaN or infinite pixel reports a
  p-value of 0 and infinite uncertainties, and does not count as converged; the p-value was 1,
  a perfect fit.
- `fit` on a `ROIBatch` without ROIs returns a result without emitters; it threw.
- On a Float32 camera whose pixel edges start far from zero (a crop), the Gaussian models,
  `SplinePSFModel` and the simulator take the pixel size from `SMLMCore.get_pixel_sizes`, as
  `JointSplinePSFModel` now does too; the first pixel's rounded width put them off by up to
  6 nm over 1,000 pixels of 0.1 µm at an origin of 150 µm.
- `generate_roi_batch`: the `:clustered` mode with a number of ROIs that its clusters do not
  divide, and the `:grid` mode with more ROIs than the sensor has places, left corners
  unset; `:clustered` threw on a sensor less than about three ROIs wide. Default emitters are
  centered in the ROI at every `roi_size`; they were at pixel 6, outside a 5-pixel ROI.
  `true_params` may have any real element type; Float64 threw for `GaussianXYNB` and
  `AstigmaticXYZNB`. A ROI larger than the sensor is refused in every mode; `:grid` gave
  unset corners.
- On a camera whose pixels are not square, the fits and `generate_roi_batch` convert a width
  with the pixel size of its own axis. The x pixel size served both axes: on pixels of 0.1313
  x 0.1258 µm the z of `AstigmaticXYZNB` was up to 29 nm off, and the width of `GaussianXYNBS`
  was wrong. A custom model that converts its widths for square pixels only is refused on
  such a camera with an `ArgumentError`.
- The lowest StatsAPI version allowed is 1.1, the first that defines `fit`. With 1.0, which was
  allowed before, `GaussMLE.fit` was a function of its own, not a method of `StatsAPI.fit`.
- Documentation: the bead calibration of `AstigmaticXYZNB` was three lines without code, and
  followed as written it put dye spots up to 61 nm too close to focus in simulations, because
  the Gaussian widths of a real spot depend on its background per photon. The 3D page now
  matches the bead images to the dye, finds the height of focus, checks the heights on the
  beads, says when `σ_z` is the scatter, and shows the spline fit, which needs no matching.
  The guides now state the order of the image axes, that an `IdealCamera` takes photoelectrons,
  and that a cut on `pvalue` drops bright real spots.

### Removed

- The `device` keyword of `GaussMLEConfig`, deprecated since 0.3 for `backend`, with the
  `GaussMLE.CPU` and `GaussMLE.GPU` types it took: pass `backend = :cpu`, `:gpu` or `:auto`.
- The unexported `GaussMLE.initialize_parameters`, a center-of-mass start for each Gaussian
  model in 0.4.2, which `fit` never called (it starts from its own estimate).
- The kernel's log-likelihood output, which no function returned, and the internal
  `GaussMLEResults` type, which nothing constructed.

### Notes

- A custom `PSFModel` must be isbits after Adapt to run on the CPU (POCL); a 3D one, or
  one whose photon and background bounds should be checked, declares two optional methods.
  Its `compute_pixel_derivatives` returns the expected count and the first derivatives, without
  the second derivatives of 0.4.2, and its `simple_initialize` an `SVector`. The Custom PSF Models
  guide lists the methods it needs.
- CPU results under KernelAbstractions 0.9 and 0.10, and CPU and GPU results, agree to what
  the stop rule allows, not to rounding: each fit stops within about 0.014 CRLB of the
  maximum of its quadratic model, so two fits of one ROI can end a few hundredths of a CRLB
  apart (measured figures in the GPU guide).
- Under KernelAbstractions 0.10 the first two CPU fits of a model in a session take
  seconds (on one workstation with 0.10.7, about 4.5 s together for `GaussianXYNBS`, which
  the workload precompiles, and 6 s for `GaussianXYNB`): the CPU kernel runs through POCL,
  which compiles at run time. Under 0.9 only the first fit compiles.
