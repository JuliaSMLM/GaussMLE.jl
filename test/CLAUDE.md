# Testing Guidelines for test/

GaussMLE follows the lab's standard test layout (admiral decisions 0007 to 0010).

## Layout

| Group | Folder | Contents | Runs on |
|---|---|---|---|
| Core | `test/*.jl` | API smoke and CPU kernel for GaussianXYNB (the Pearson statistic on a hand-computed 3x3 ROI, sCMOS chi2 equal to the Pearson sum at the fitted parameters, a 1,000-ROI sCMOS batch), values, uncertainties, scatter and p-values of the Gaussian models against a Float64 model written in the test, on pixels that are not square and with a parameter held fixed (`independent_uncertainties.jl`), bounds in reverse order and step limits that are not positive refused by name (`bound_order.jl`), models given in other number types than Float32 fitted as the same model (`model_number_types.jl`), empty batches, non-finite pixels, calibrations without a width at some z, and dead sCMOS pixels, for each value that marks one in a camera map and each kind of value in the image there (`unusable_inputs.jl`), the second start of AstigmaticXYZNB (`astigmatic_second_start.jl`), CRLB of bright emitters (N = 1e3, 1e5, 1e6) against a Float64 reference for all four Gaussian models and SplinePSFModel, the Gaussian fits' stop (noise-free fits within 0.015 CRLB of the truth, a noisy fit within 0.015 CRLB of a 500-pass fit) and step rules (the trial step scaled whole to the step limits, the first step scaled whole, not clamped per parameter, SMLMSim ROIs that earlier rules ran to the cap stopping within 8 or 20 passes, a bright fit to a mismatched PSF width stopping, a fit whose next step rounds away ending early, a fit with its background held at zero, a parameter fixed by equal bounds with no information held, a fit capped one pass before its stop counted out of `n_converged`), SplinePSFModel fixed z starts leaving a wrong z well, the spline end start (`_end_start` at both ends and in the middle, `starts = 1` one fit, the win rule's margin of 0.5 in log-likelihood plus the rounding bound of the two Float32 sums, and its non-finite cases, a ROI whose best fit lies 2e-6 µm inside the z bound keeping it, a 129 x 129 ROI of alike pixels whose sums round by 1.69 keeping the earlier start with finite uncertainties, objectives near floatmax not overflowing the bound, a scene where only the end start reaches the emitter), sCMOS variance-map indexing regression and rejection of ROIs off the sensor, `fit(Array; variance_map)` shapes (`(box, box)`, `(box, box, n)`, tiled, a wrong one refused), the memory estimate counting a 2048 x 2048 camera map, a negative or non-finite read-noise variance refused, sCMOS simulation reading calibration maps as (y, x), a permanent one-ROI out-of-memory error ending after three tries, a poll that waited resetting that count, a non-OOM resource error pausing between tries (fake vendor), the precompile workload having run, `(box, box)` map memory counted at its real size, fits pinned on a position bound, a fitted width on its lower or upper limit (either of two widths) and a singular Fisher matrix (three simulated ROIs: pinned on a bound, singular to accumulation error, and singular in the kernel alone, each meeting its convergence test; `_invert_fisher` with a constructed pivot in the accumulation band, IdealCamera emitter outside the box, z on a spline bound) reporting `Inf` uncertainties while parameters held fixed (equal bounds) stay finite, default bounds from the actual box, SplinePSFModel with IdealCamera (CPU fit, pixel integration, total photons at every z, density guard, dispatch, rectangular pixels, Array pixel size, bright emitters, objective maximum with negative pixels, truths beyond a z_range end finishing on the bound, a NaN pixel), JointSplinePSFModel (construction from a MultiChannelPSF and its refusals, among them a reference registration that is not exactly the identity and a 2D channel; one IdealCamera pair fit near the truth on two cameras with different pixel sizes and a mirrored registration; the pair checks: refused are corners left at 1, ROIs that overlap on the camera axes but not along a rotated registration's diagonal, a ROI off its camera, unevenly spaced pixel edges (evenly spaced Float32 edges far from zero pass), a zero or NaN sCMOS gain, counts not finite after calibration, constraints of the wrong size; warned about and fitted unchanged are swapped batches, a ROI 2 moved by 4 pixels in every pair, in one pair, and in every pair of a 4-pair batch, and a registration 2 pixels wrong judged from the pairs away from the edges; a valid batch and a batch clamped at one edge give no warning; pairs clamped at a sensor edge and an even box fitted with finite uncertainties; one ROI 2 placed 4 pixels from its emitter fitted with infinite uncertainties (its table does not reach ROI 2's far columns) while a dark image's ROI in the same position keeps them; a Float32 camera 4 mm from the origin giving the true position; every pair's offset in the result's metadata; a dark second image's ROI ten columns away fitted the same, a dark reference ROI moved off its pair refused; edges of an exact type accepted; the start with an image that receives no light, at any level of that image; the z start on a bright background against the same scan in Float64; the kernel's expected counts and derivatives against `MicroscopePSFs.integrate_pixels` at `channel_position` and central differences, at a rotated, scaled and mirrored registration with two different PSFs, non-square pixels and camera origins away from zero; `Emitter3DFitJoint`) | GitHub CI (Julia min and 1); at most 2 min |
| QA | `test/qa/` | Aqua, ExplicitImports, docstrings for every public name, docstring doctests | GitHub CI, its own job |
| GPU | `test/gpu/` | GPU kernel, CPU vs GPU agreement, performance benchmark with std/CRLB checks, vendor routing and resource-error classification for the retry loop, one 3000-ROI launch against the CPU (AMD runs in workgroups of 64), no device memory of a fit left after it and the pool trimmed, with the garbage collector off, in one batch and four and on the per-thread stream, and the CUDA.jl 6 trim available (CUDA), CUDA free-memory query fallback, NVML device under `CUDA_VISIBLE_DEVICES`, contention check, CPU/GPU agreement on pixels that are not square and with a parameter held fixed, an astigmatic calibration without a width at some z (`astigmatic_negative_width.jl`), dead sCMOS pixels beside 400 molecules, 10 marks with 5 image values each (`dead_pixels.jl`), spline CPU/GPU agreement and GPU bias/CRLB per z band, spline/AstigmaticXYZNB throughput at box 13 and 15, spline `:auto` uses GPU, JointSplinePSFModel CPU/GPU agreement (both cameras, several batches) | CUDA or AMD GPU |
| Long | `test/long/` | Monte Carlo validation: bias and std vs CRLB for the four Gaussian models with both cameras; every Gaussian model and camera against an independent Float64 maximizer of the fit objective (99.9 % of filtered fits within 0.1 CRLB of the higher of the maxima reached from the fit and from the truth, `independent_maximum.jl`); the 10,000-ROI sCMOS batch POCL work-group regression; the CPU path of GaussianXYNBS and GaussianXYNBSXSY; SplinePSFModel with an SCMOSCamera (raw-ADU recovery, objective maximum including pixels with data + read-noise variance <= 0, truths beyond a z_range end, rectangular pixels); IdealCamera p-value calibration (fraction below 0.05 at bg 1 and 2 on SMLMSim boxes, two-emitter boxes rejected); separate SplinePSFModel CPU validation with IdealCamera using MicroscopePSFs.integrate_pixels data, including photon bias per z band; JointSplinePSFModel bias, std/CRLB and p-values for IdealCamera and SCMOSCamera pairs, the joint CRLB below each image's alone, and an image with zero transmission reproducing the one-image fit; the spline end start for one image and for two (a focus 0.075 µm inside the end of z_range, an emitter between them: 90 % within 0.03 µm of the truth; `starts = 1` running no end start on those ROIs); the bead calibration of the 3D documentation page, its code run as printed: on two cameras' pixel sizes dye spots of a diffraction PSF right to 22 nm within 0.4 µm of focus, the spline fit to 8 nm with σ_z equal to the scatter (`astigmatic_calibration.jl`) | lab machine |

Spline tests treat the callable as a point PSF. A MicroscopePSFs PSF is a normalized photon
density in µm^-2, so N is total photons and an input stack must have that normalization.
A plain callable is normalized on the reference plane: N is the photons within the
`lateral_range` patch at `z_ref`, and its energy must be the same at every z. The Core
total-photon test and Long spline tests render independently with
`MicroscopePSFs.integrate_pixels(...; sampling = 8)`.

Each kernel specialization (model, camera) costs 3 to 20 s to compile on Julia 1.11 under
`--check-bounds=yes`, which `Pkg.test` uses, and that compile is a large part of Core's time. Core
therefore keeps its fits to few specializations: GaussianXYNB (both cameras), SplinePSFModel
with IdealCamera, JointSplinePSFModel (IdealCamera pairs, and one sCMOS pair for the
calibration checks), and for the other Gaussian models a few small fits (the CRLB, bound,
start and interface tests); their Monte Carlo validation and the sCMOS spline run in Long.
Measure Core's time at the Julia floor (1.11) with the machine's load average noted.

Camera noise in spline fixtures comes from SMLMSim (`poisson_noise`, `scmos_noise`, test
extras in the root and GPU environments), not local code (lab decision 0032). Expected
counts come from `GaussMLE.evaluate_psf` or `MicroscopePSFs.integrate_pixels`. SMLMSim's
noise draws from the global generator, so a fixture calls `Random.seed!`.
`test/long/utils/spline_psf_helpers.jl` holds the spline helpers that Core's
`spline_psf_model.jl` and Long's `spline_psf_scmos.jl` share; `test/long/utils/joint_helpers.jl`
renders two-image data by MicroscopePSFs' MultiChannelPSF forward law for the
JointSplinePSFModel tests in Core, Long and GPU (noise from SMLMSim). Those tests need
MultiChannelPSF (MicroscopePSFs 0.5.7 or later) and report with `@info` when it is missing.
`joint_expected` clamps each ROI to its camera, as SMLMBoxer does. A test camera that is a
crop of a sensor is built from explicit pixel edges
(`IdealCamera(joint_edges(65, 64, 0.12), ...)`): a camera built from a pixel range starts
at 0 whatever the range's first pixel, and a joint fit refuses a ROI that is off its camera.

- `test/runtests.jl` is the lab template, identical in every package: never edit it.
- `test/test_groups.toml` declares the groups.
- `test/qa/qa.jl` is the lab template; a check is opted out only with the reason beside it.
- Each file runs in its own module and `@testset`, so each file starts with its own `using` lines.
- Helpers a file `include`s go in a `utils/` subfolder of its group folder (not run as tests).
  A helper two groups share lives in one group's helper folder and the other includes it by
  relative path: `test/long/utils/validation_utils.jl` is also included by the GPU benchmark.
  Never put a helper in `test/` itself: every `test/*.jl` runs as a Core file.
- `test/gpu/gpu_memory_query.jl` and `test/gpu/nvml_device_index.jl` cover CUDA only.
  They check free-memory fallback, contention and NVML indices under `CUDA_VISIBLE_DEVICES`.
  Their bodies run when `CUDA.functional()`; otherwise an `@info` line names the file
  and explains that it covers the CUDA vendor only.

## Running

```bash
julia --project -e 'using Pkg; Pkg.test()'                   # Core
GROUP=QA julia --project -e 'using Pkg; Pkg.test()'          # one group; "GPU,Long" for several
GROUP=Everything julia --project -e 'using Pkg; Pkg.test()'  # every group this machine can run
```

## Rules

- **No @test_skip**: a failing test is information; fix the code or the test.
- Core stays under 2 minutes on a GitHub runner, counting first-call compile. A test that pushes
  it over moves to Long (CPU) or GPU.
- New or changed public behaviour gets tests of its documented contract; a bug fix gets one
  regression test. No tests of private helpers, no duplicates of behaviour tested elsewhere.
- Exception: GaussMLE's GPU memory, contention and poll helpers (`_gpu_free_memory`,
  `_gpu_contended`, `_poll_gpu`) are tested directly because their failure paths cannot
  be reached through `fit` on a lab machine: NVML memory info is missing only on GPUs
  such as the DGX Spark GB10, and a failed poll needs more GPU memory than exists.
  A contended GPU needs another process at high compute on the same GPU, which a test
  cannot arrange, so `_gpu_contended` injects the process and utilization queries.
- Exception: `_gpu_vendor` is tested directly because `fit` does not expose which vendor
  ran: `info.backend` is `:gpu` for both CUDA and AMD.
- Exception: `_release_gpu_context` runs only after a GPU failure mid-fit, which `fit`
  cannot reach on a lab machine, and its catch once hid a renamed CUDA function. Test
  it directly in a separate Julia process to preserve the test process's CUDA context.
- Report the test count per group before and after every change.
- Statistical tests seed their RNG or compare on a tolerance that holds for any draw.
