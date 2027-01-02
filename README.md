# GaussMLE.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaSMLM.github.io/GaussMLE.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaSMLM.github.io/GaussMLE.jl/dev/)
[![Build Status](https://github.com/JuliaSMLM/GaussMLE.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaSMLM/GaussMLE.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaSMLM/GaussMLE.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaSMLM/GaussMLE.jl)

Fast Maximum Likelihood Estimation of Gaussian PSF parameters for single-molecule localization microscopy. Automatic GPU acceleration with CPU fallback.

## Installation

```julia
using Pkg
Pkg.add("GaussMLE")
```

GaussMLE 0.5 supports KernelAbstractions 0.9 and 0.10. Reactant (every version from
0.2.23 to at least 0.2.304) caps KernelAbstractions at 0.9, so an environment with Reactant
(for example PSFLearning or SMLMDeepFit) resolves GaussMLE 0.5 with KernelAbstractions 0.9
and CUDA 5 (5.9 or later). That environment runs the CPU and CUDA paths but not AMD
GPUs, because AMDGPU 2.10 requires KernelAbstractions 0.10. A fresh environment resolves
KernelAbstractions 0.10 and CUDA 6.5, which also run AMD GPUs.
CUDA is supported at 5.9 to 5.x and 6.5.1 or later. CUDA 6.0 to 6.4 are excluded: 6.5 is
the first CUDA 6 that allows KernelAbstractions 0.10 (6.0 to 6.4 allow only 0.9, per the
General registry), and 6.0 to 6.4 are untested with GaussMLE. CUDA 6.5.0 is excluded
because its synchronization after a fit does not return memory freed outside the memory
pool (`JULIA_CUDA_MEMORY_POOL=none`) to the driver; 6.5.1 does.

## Quick Start

```julia
using GaussMLE

# Input: a ROIBatch from your detection pipeline; here 1,000 simulated ROIs
camera = IdealCamera(512, 512, 0.1)  # 0.1 μm pixels
batch = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 1000)

# Fit: returns (BasicSMLD, GaussMLEFitInfo)
smld, info = fit(batch, GaussMLEConfig(
    psf_model    = GaussianXYNB(0.13f0),  # fixed-σ Gaussian, σ in μm
    backend      = :auto,                  # :cpu, :gpu, or :auto (GPU w/ CPU fallback)
    iterations   = 100,                    # cap on Levenberg-Marquardt pixel passes (default)
    batch_size   = 10_000,                 # ROIs per GPU kernel launch
))

# Output: positions and CRLB uncertainties in μm
smld.emitters[1].x, smld.emitters[1].σ_x

# A fit that measured nothing, as in an empty ROI, has infinite uncertainties: leave it out
good = @filter(smld, σ_x < 0.020)
```

Your own ROIs go in as `ROIBatch(data, x_corners, y_corners, frames, camera)`, with `data[y, x, roi]` in photoelectrons for an `IdealCamera` (camera counts for an `SCMOSCamera`) and corners counted from 1; the [guide](https://JuliaSMLM.github.io/GaussMLE.jl/dev/guide/getting_started/) has the details.

For complete SMLM workflows (detection + fitting + rendering), see [SMLMAnalysis.jl](https://github.com/JuliaSMLM/SMLMAnalysis.jl).

GPU fitting prefers CUDA, which comes with GaussMLE. To use an AMD GPU when CUDA is not
functional, add AMDGPU to your environment and load `using AMDGPU` before `fit`. Under WSL2
with AMDGPU 2.12 or newer, first set AMDGPU to use the installed ROCm with
`AMDGPU.set_rocm_version!(local_rocm = true)` and restart Julia. CUDA scheduling prefers context-free NVML memory polling,
with CUDA queries as a fallback; NVML contention checks apply only to NVML queries.
AMD scheduling uses HIP free memory without a contention check. See the
[GPU guide](https://JuliaSMLM.github.io/GaussMLE.jl/dev/guide/gpu/) for details.

## PSF Models

Spatial PSF calibration parameters are specified in microns for camera-independence; Ax, Ay, Bx and By are dimensionless. Internally, x, y and lateral widths use pixels, while astigmatic z, γ and d remain in microns.

| Model | Constructor | Fitted Parameters | Use Case |
|-------|-------------|-------------------|----------|
| `GaussianXYNB` | `GaussianXYNB(σ)` | x, y, N, bg | Fixed-width 2D Gaussian |
| `GaussianXYNBS` | `GaussianXYNBS()` | x, y, N, bg, σ | Variable-width 2D Gaussian |
| `GaussianXYNBSXSY` | `GaussianXYNBSXSY()` | x, y, N, bg, σx, σy | Anisotropic 2D Gaussian |
| `AstigmaticXYZNB` | `AstigmaticXYZNB{T}(σx₀, σy₀, Ax, Ay, Bx, By, γ, d)` | x, y, z, N, bg | 3D astigmatic localization |
| `SplinePSFModel` | `SplinePSFModel(psf; pixel_size)` | x, y, z, N, bg | Tabulated or learned 3D PSF |
| `JointSplinePSFModel` | `JointSplinePSFModel(mc; pixel_size)` | x, y, z, N, bg, bg2 | One emitter in two images (a two-channel MicroscopePSFs `MultiChannelPSF`), fitted with `fit((batch1, batch2), fitter)` |

## Output Format

`fit()` returns `(BasicSMLD, GaussMLEFitInfo)`. The emitter type in `BasicSMLD` depends on the PSF model:

| PSF Model | Emitter Type | Extra Fields |
|-----------|-------------|--------------|
| `GaussianXYNB` | `Emitter2DFitGaussMLE` | pvalue |
| `GaussianXYNBS` | `Emitter2DFitSigma` | σ, σ_σ, pvalue |
| `GaussianXYNBSXSY` | `Emitter2DFitSigmaXY` | σx, σy, σ_σx, σ_σy, pvalue |
| `AstigmaticXYZNB` | `Emitter3DFitGaussMLE` | z, σ_z, σ_xz, σ_yz, pvalue |
| `SplinePSFModel` | `Emitter3DFitGaussMLE` | z, σ_z, σ_xz, σ_yz, pvalue |
| `JointSplinePSFModel` | `Emitter3DFitJoint` | z, σ_z, σ_xz, σ_yz, pvalue, bg2, σ_bg2 |

All emitters include: `x`, `y`, `photons`, `bg`, `σ_x`, `σ_y`, `σ_xy`, `σ_photons`, `σ_bg`, `pvalue`, `frame`.

For IdealCamera fits, `photons` and `σ_photons` use photons, and `bg` and `σ_bg` use photons/pixel. For sCMOS fits, these fields use electrons and electrons/pixel respectively, without quantum-efficiency correction.

`GaussMLEFitInfo` fields:

| Field | Description |
|-------|-------------|
| `elapsed_s` | Wall time (seconds) |
| `backend` | `:cpu` or `:gpu` (never `:auto`) |
| `device_id` | GPU index (0-based) or -1 for CPU |
| `n_fits` | Number of ROIs processed |
| `n_converged` | Number of fits that met their convergence test before the `iterations` cap (for a model with several starts, the start it keeps) |
| `batch_size` | Actual batch size used |
| `n_batches` | Number of batches |
| `memory_per_batch` | Estimated bytes per batch |

## Performance

Fits per second on an AMD Ryzen 9 5950X (16 threads) and an NVIDIA RTX 4090 (CUDA.jl 6), simulated 11x11 ROIs, default fit settings; times include the transfers to and from the GPU:

| Model | CPU, 10K fits | GPU, 10K fits | GPU, 100K fits in one batch |
|-------|--------------:|--------------:|----------------------------:|
| GaussianXYNB (ideal) | 200,000 | 2,500,000 | 1,700,000 |
| GaussianXYNB (sCMOS) | 190,000 | 1,700,000 | 1,200,000 |
| GaussianXYNBS (ideal) | 170,000 | 1,700,000 | 1,700,000 |
| GaussianXYNBSXSY (ideal) | 67,000 | 1,800,000 | 1,600,000 |
| AstigmaticXYZNB (ideal) | 91,000 | 1,000,000 | 1,400,000 |
| SplinePSFModel (ideal) | 17,000 | 400,000 | 770,000 |
| JointSplinePSFModel (ideal, two ROIs per fit) | 11,000 | 170,000 | 290,000 |

Each number is the mean of the same two runs of every row (best of three timed fits after a warm-up fit); the two runs differed by up to 6 % on the CPU and 19 % on the GPU. The spline rows fit a tabulated astigmatic PSF with a `z_range` of ±0.6 µm from the default 5 z starts, plus one from an end of the range for a fit near that end, so each costs up to 6 Levenberg-Marquardt fits. The 100K column sets `batch_size = 100_000`; the default is 10K ROIs per GPU batch. Run the GPU test group (`GROUP=GPU julia --project -e 'using Pkg; Pkg.test()'`) to benchmark your hardware.

## Algorithm Reference

MLE fitting algorithm:

> Smith, C., Joseph, N., Rieger, B. et al. "Fast, single-molecule localization that achieves theoretically minimum uncertainty." *Nat Methods* **7**, 373-375 (2010). [DOI: 10.1038/nmeth.1449](https://doi.org/10.1038/nmeth.1449)

sCMOS pixel-dependent noise model:

> Huang, F., Hartwich, T.M.P., Rivera-Molina, F.E. et al. "Video-rate nanoscopy using sCMOS camera-specific single-molecule localization algorithms." *Nat Methods* **10**, 653-658 (2013). [DOI: 10.1038/nmeth.2488](https://doi.org/10.1038/nmeth.2488)

## Related Packages

- **[SMLMAnalysis.jl](https://github.com/JuliaSMLM/SMLMAnalysis.jl)** - Complete SMLM workflow (detection + fitting + rendering)
- **[SMLMData.jl](https://github.com/JuliaSMLM/SMLMData.jl)** - Core data types for SMLM
- **[SMLMSim.jl](https://github.com/JuliaSMLM/SMLMSim.jl)** - SMLM data simulation
- **[MicroscopePSFs.jl](https://github.com/JuliaSMLM/MicroscopePSFs.jl)** - PSF models

## License

MIT License - see [LICENSE](LICENSE) file for details.
