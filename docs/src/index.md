# GaussMLE.jl

Fast Maximum Likelihood Estimation of Gaussian PSF parameters for single-molecule localization microscopy. Automatic GPU acceleration with CPU fallback.

## Installation

```julia
using Pkg
Pkg.add("GaussMLE")
```

## Quick Start

```julia
using GaussMLE

# 1. Define camera (provides pixel size for unit conversion)
camera = IdealCamera(0:511, 0:511, 0.1)  # 512×512 sensor, 100nm pixels

# 2. Create ROIBatch (typically from SMLMBoxer.jl, here using test generator)
batch = generate_roi_batch(
    camera,
    GaussianXYNB(0.13f0),  # PSF σ = 130nm
    n_rois = 100,
    roi_size = 11
)

# 3. Create fitter and fit
fitter = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))
smld, info = fit(batch, fitter)

# 4. Results in microns (camera pixel_size used for conversion)
for e in smld.emitters[1:3]
    println("Position: ($(e.x), $(e.y)) μm ± ($(e.σ_x*1000), $(e.σ_y*1000)) nm")
end
```

!!! note "Re-exports from SMLMData"
    GaussMLE re-exports `ROIBatch`, `IdealCamera`, `SCMOSCamera`, and `@filter` from SMLMData.jl.

## Overview

**GaussMLE.jl** fits Gaussian and tabulated PSF models to regions of interest (ROIs) of single-molecule localization microscopy data, on the CPU and on CUDA and AMD GPUs, for ideal and sCMOS cameras.

### Key Features

- **Multiple PSF Models**: 2D Gaussian (fixed/variable sigma), 3D astigmatic, and tabulated
  3D PSFs on CPU and GPU
- **Physical Units**: Spatial PSF calibration parameters in microns (camera-independent); Ax, Ay, Bx and By are dimensionless
- **Automatic GPU Acceleration**: CUDA or AMD (with AMDGPU loaded), with CPU fallback
- **Camera Models**: Ideal (Poisson) and sCMOS (pixel-dependent noise)
- **CRLB Uncertainties**: Cramer-Rao lower bound for each parameter
- **SMLMData Integration**: Returns `BasicSMLD` with ecosystem-compatible emitter types

### Unit Convention

**User-facing spatial parameters use physical units (microns)**:
- PSF widths: specified in microns (e.g., `GaussianXYNB(0.13f0)` for 130nm PSF)
- Output positions: microns
- Output spatial uncertainties: microns
- Internally, x, y and lateral widths use pixels based on camera pixel size; astigmatic z, γ and d remain in microns
- Astigmatic coefficients Ax, Ay, Bx and By are dimensionless

The fitting path currently requires Float32 PSF models; use `f0` literals for their calibration parameters.

### Supported PSF Models

| Model | Parameters | Use Case |
|-------|------------|----------|
| `GaussianXYNB(sigma)` | x, y, N, bg | Fixed PSF width |
| `GaussianXYNBS()` | x, y, N, bg, sigma | Variable PSF width |
| `GaussianXYNBSXSY()` | x, y, N, bg, sigma_x, sigma_y | Anisotropic PSF |
| `AstigmaticXYZNB{T}(...)` | x, y, z, N, bg | 3D astigmatic imaging |
| `SplinePSFModel(psf; ...)` | x, y, z, N, bg | Calibrated tabulated or learned 3D PSF |
| `JointSplinePSFModel(mc; ...)` | x, y, z, N, bg, bg2 | One emitter in two images, a tabulated PSF per image |

## Typical SMLM Pipeline

In a real workflow, ROIs come from a boxer that detects candidates in raw movie frames:

```
Raw Movie → SMLMBoxer.jl → ROIBatch → GaussMLE.fit() → BasicSMLD → Analysis
```

## Examples

The examples continue the Quick Start and fit its `batch`.

### Variable PSF Width

```julia
using GaussMLE
using Statistics

# Fit PSF width per localization
fitter = GaussMLEConfig(psf_model = GaussianXYNBS())
smld, info = fit(batch, fitter)

# Access fitted sigma from Emitter2DFitSigma type
sigmas = [e.σ for e in smld.emitters]
println("Mean sigma: $(mean(sigmas)) microns")
```

### GPU Acceleration

CUDA is preferred and comes with GaussMLE. To use an AMD GPU when CUDA is not functional,
add AMDGPU to your environment and load `using AMDGPU`
before `fit`; see [GPU Support](@ref), which also covers selecting the installed ROCm
under WSL2.

```julia
using GaussMLE

# Auto-detect backend (default: GPU if available, CPU fallback)
fitter = GaussMLEConfig(backend = :auto, batch_size = 5000)
smld, info = fit(batch, fitter)
println("Ran on $(info.backend)")  # :cpu or :gpu
```

### sCMOS Camera

The sCMOS noise model follows [Huang et al. (2013)](https://doi.org/10.1038/nmeth.2488):

```julia
using GaussMLE

# Create sCMOS camera with calibration
readnoise_map = fill(1.6f0, 512, 512)
camera = SCMOSCamera(
    512, 512, 0.065f0,  # nx, ny, pixel_size (μm)
    readnoise_map;      # Per-pixel readnoise σ (electrons)
    offset = 100.0f0,   # Dark level (ADU)
    gain = 0.5f0,       # Conversion (e⁻/ADU)
    qe = 0.82f0         # Quantum efficiency
)

# Generate or load ROI data with camera
batch = generate_roi_batch(camera, GaussianXYNB(0.13f0), n_rois = 1000)

# Fit - automatically uses variance map from camera
fitter = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))
smld, info = fit(batch, fitter)
```

### 3D Astigmatic Localization

```julia
using GaussMLE

# Astigmatic PSF calibration (all spatial params in microns)
psf_3d = AstigmaticXYZNB{Float32}(
    0.13f0, 0.13f0,  # sigma_x0, sigma_y0
    0.05f0, 0.05f0,  # Ax, Ay
    0.3f0, 0.3f0,    # Bx, By
    0.05f0,          # gamma
    0.4f0            # d
)

# In place of your ROIs: 100 simulated ones
camera = IdealCamera(0:511, 0:511, 0.1)
batch = generate_roi_batch(camera, psf_3d, n_rois = 100, roi_size = 13)

fitter = GaussMLEConfig(psf_model = psf_3d)
smld, info = fit(batch, fitter)

# Z positions from Emitter3DFitGaussMLE type
z_positions = [e.z for e in smld.emitters]
z_precision = [e.σ_z for e in smld.emitters]
```

## Output Format

### BasicSMLD with Emitter Types

`fit()` returns a tuple of `(SMLMData.BasicSMLD, GaussMLEFitInfo)` containing a vector of emitter structs and fit metadata:

```julia
smld, info = fit(batch, fitter)

# Access emitters
for e in smld.emitters
    println("x=$(e.x), y=$(e.y), photons=$(e.photons), σ_x=$(e.σ_x)")
end
```

**Emitter type depends on PSF model:**

| PSF Model | Emitter Type | Fitted Parameters |
|-----------|--------------|-------------------|
| `GaussianXYNB` | `Emitter2DFitGaussMLE` | x, y, photons, bg |
| `GaussianXYNBS` | `Emitter2DFitSigma` | + σ (PSF width) |
| `GaussianXYNBSXSY` | `Emitter2DFitSigmaXY` | + σx, σy (PSF widths) |
| `AstigmaticXYZNB` | `Emitter3DFitGaussMLE` | x, y, z, photons, bg |
| `SplinePSFModel` | `Emitter3DFitGaussMLE` | x, y, z, photons, bg |
| `JointSplinePSFModel` | `Emitter3DFitJoint` | x, y, z, photons, bg, bg2 |

### Emitter2DFitGaussMLE Fields

The base 2D emitter type (`Emitter2DFitGaussMLE`) contains:

| Field | Description | Units |
|-------|-------------|-------|
| `x`, `y` | Fitted position | microns |
| `photons` | Total signal | photons (IdealCamera), electrons (sCMOS) |
| `bg` | Background level | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `σ_x`, `σ_y` | Position uncertainty (CRLB); `Inf` for a fit that found no emitter or did not measure it: one on a position, photon or width bound, a spline fit whose table does not reach its whole ROI, a ROI with an unusable pixel, or a Fisher matrix singular to working precision | microns |
| `σ_xy` | Position covariance (off-diagonal of Fisher matrix inverse) | microns² |
| `σ_photons` | Signal uncertainty | photons (IdealCamera), electrons (sCMOS) |
| `σ_bg` | Background uncertainty | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `pvalue` | Goodness-of-fit p-value (Pearson χ² statistic, df = pixels − fitted parameters) | 0-1 |
| `frame` | Frame number | integer |
| `dataset`, `track_id`, `id` | Metadata fields | integer |

### Filtering with SMLMData

Use the `@filter` macro from SMLMData for quality control:

```julia
using GaussMLE

smld, info = fit(batch, fitter)

# Filter by precision and photon count
good = @filter(smld, σ_x < 0.020 && photons > 500)

# Filter by multiple criteria
precise = @filter(smld, σ_x < 0.015 && σ_y < 0.015 && bg < 50)

println("Kept $(length(good.emitters)) / $(length(smld.emitters)) localizations")
```

## Mathematical Foundation

The Gaussian expectation model for pixel (i,j) is:

```math
\mu_{i,j}(\theta) = \theta_{bg} + \theta_N \int_{i-0.5}^{i+0.5} \int_{j-0.5}^{j+0.5}
\frac{1}{2\pi \sigma_x \sigma_y} \exp\left(-\frac{(x-\theta_x)^2}{2\sigma_x^2} - \frac{(y-\theta_y)^2}{2\sigma_y^2}\right) dx \, dy
```

Every model is fitted by Levenberg-Marquardt on the full Fisher Information matrix, which also gives the CRLB uncertainties at the fitted point; every fit stops once converged. The `pvalue` is the Pearson statistic $\sum (d-\mu)^2/(\mu+v)$ against $\chi^2(\mathrm{df})$ for both cameras, not the objective the fit maximizes.

## References

This package implements algorithms from:

**MLE Algorithm:**
> Smith, C.S., Joseph, N., Rieger, B., & Lidke, K.A. (2010). Fast, single-molecule localization that achieves theoretically minimum uncertainty. *Nature Methods*, 7(5), 373-375. [DOI: 10.1038/nmeth.1449](https://doi.org/10.1038/nmeth.1449)

**sCMOS Camera Model:**
> Huang, F., Hartwich, T.M.P., Rivera-Molina, F.E., et al. (2013). Video-rate nanoscopy using sCMOS camera-specific single-molecule localization algorithms. *Nature Methods*, 10(7), 653-658. [DOI: 10.1038/nmeth.2488](https://doi.org/10.1038/nmeth.2488)

## Related Packages

- **[SMLMData.jl](https://github.com/JuliaSMLM/SMLMData.jl)** - Core SMLM data types
- **[SMLMSim.jl](https://github.com/JuliaSMLM/SMLMSim.jl)** - SMLM simulation
- **[MicroscopePSFs.jl](https://github.com/JuliaSMLM/MicroscopePSFs.jl)** - PSF models
