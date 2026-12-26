# Getting Started

## Installation

```julia
using Pkg
Pkg.add("GaussMLE")
```

GaussMLE re-exports `ROIBatch`, `IdealCamera`, `SCMOSCamera`, and `@filter` from SMLMData.jl.

!!! info "Unit Convention"
    PSF parameters and output positions are in **microns**. The camera's `pixel_size` handles all internal conversions.

## Basic Workflow

### Step 1: Define Camera and PSF

```julia
using GaussMLE

# Camera model (defines pixel size for unit conversion)
camera = IdealCamera(0:1023, 0:1023, 0.1)  # 100nm pixels

# PSF model (sigma in microns, from your PSF calibration)
psf = GaussianXYNB(0.13f0)  # 130nm PSF width
```

### Step 2: Create or Load ROIBatch

In a real workflow, `ROIBatch` comes from SMLMBoxer.jl:

```
Raw Movie → SMLMBoxer.jl → ROIBatch → GaussMLE.fit() → BasicSMLD
```

For testing, use `generate_roi_batch()`:

```julia
batch = generate_roi_batch(camera, psf, n_rois=100, roi_size=11)
```

### Step 3: Fit and Access Results

```julia
fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)

# Results are in microns (camera coordinates)
for e in smld.emitters[1:3]
    println("Position: ($(e.x), $(e.y)) μm")
    println("Precision: $(e.σ_x * 1000) nm")
end
```

## Complete Example

```julia
using GaussMLE
using Statistics

# 1. Camera defines pixel size
camera = IdealCamera(0:1023, 0:1023, 0.1)  # 100nm pixels

# 2. PSF from calibration (in microns)
psf = GaussianXYNB(0.13f0)  # 130nm

# 3. Generate test data (or load from SMLMBoxer)
batch = generate_roi_batch(camera, psf, n_rois=100, roi_size=11)

# 4. Fit
fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)

# 5. Results in microns
println("Fitted: $(length(smld.emitters)) localizations")
x_positions = [e.x for e in smld.emitters]
y_positions = [e.y for e in smld.emitters]
photons = [e.photons for e in smld.emitters]
precisions_x = [e.σ_x for e in smld.emitters]

println("Mean position: ($(round(mean(x_positions), digits=2)), $(round(mean(y_positions), digits=2))) microns")
println("Mean photons: $(round(mean(photons), digits=1))")
println("Mean precision: $(round(mean(precisions_x)*1000, digits=1)) nm")
```

## Understanding the Output

### BasicSMLD Structure

The `fit()` function returns a tuple `(smld, info)` where `smld` is a `SMLMData.BasicSMLD` containing:

- `emitters`: Vector of emitter objects with fitted parameters
- `camera`: Camera model used for fitting
- `metadata`: Additional information

### Emitter Types

Different PSF models return different emitter types, all subtypes of `SMLMData.AbstractEmitter`:

| PSF Model | Emitter Type | Additional Fields |
|-----------|--------------|-------------------|
| `GaussianXYNB` | `Emitter2DFitGaussMLE` | (base type) |
| `GaussianXYNBS` | `Emitter2DFitSigma` | `σ`, `σ_σ` (fitted PSF width) |
| `GaussianXYNBSXSY` | `Emitter2DFitSigmaXY` | `σx`, `σy` (fitted PSF widths) |
| `AstigmaticXYZNB` | `Emitter3DFitGaussMLE` | `z`, `σ_z` (z-position) |
| `SplinePSFModel` | `Emitter3DFitGaussMLE` | `z`, `σ_z` (tabulated 3D PSF) |
| `JointSplinePSFModel` | `Emitter3DFitJoint` | `z`, `σ_z`, `bg2`, `σ_bg2` (one emitter in two images) |

### Emitter2DFitGaussMLE Fields

All 2D emitter types include these base fields:

| Field | Description | Units |
|-------|-------------|-------|
| `x`, `y` | Fitted position | microns |
| `photons` | Total signal | photons (IdealCamera), electrons (sCMOS) |
| `bg` | Background level | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `σ_x`, `σ_y` | Position uncertainty (CRLB); `Inf` for a fit that found no emitter or did not measure it: one on a position, photon or width bound, a spline fit that lost light beyond the end of its table, a ROI with a NaN pixel, or a Fisher matrix singular to working precision | microns |
| `σ_xy` | Position covariance (off-diagonal of Fisher matrix inverse) | microns² |
| `σ_photons` | Signal uncertainty | photons (IdealCamera), electrons (sCMOS) |
| `σ_bg` | Background uncertainty | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `pvalue` | Goodness-of-fit p-value (Pearson χ² statistic, df = pixels − fitted parameters) | 0-1 |
| `frame` | Frame number | integer |
| `dataset`, `track_id`, `id` | Metadata fields | integer |

### Filtering Results

Use SMLMData's `@filter` macro for quality control:

```julia
using GaussMLE

smld, info = fit(batch, fitter)

# Filter by precision and photon count
good = @filter(smld, σ_x < 0.020 && photons > 500)

# Filter by multiple criteria
precise = @filter(smld, σ_x < 0.015 && σ_y < 0.015 && bg < 50)

println("Kept $(length(good.emitters)) / $(length(smld.emitters)) localizations")
```

## Working with ROIBatch

In a typical SMLM pipeline, `ROIBatch` comes from SMLMBoxer.jl which detects candidates and extracts ROIs from raw movie frames:

```
Raw Movie → SMLMBoxer.jl → ROIBatch → GaussMLE.fit() → BasicSMLD → Analysis
```

### Wrapping an Array in ROIBatch

If you cut the ROIs yourself, wrap the array in a `ROIBatch` with your camera. These things
have to be right, because a wrong one gives wrong results, some without a warning:

- **The order of the axes.** The array is `data[row, column, roi]`: the first index is y, the
  second is x. Images stored `[x, y]` give swapped positions and, in a 3D astigmatic fit, z of the
  wrong sign with a good p-value. `permutedims(data, (2, 1, 3))` turns them.
- **The unit of the values.** With an `IdealCamera` they must be photoelectrons,
  `gain .* (counts .- offset)` with the gain in electrons per count. Camera counts as recorded
  give wrong photons, backgrounds and p-values, and with only the offset subtracted, wrong
  uncertainties too. For an sCMOS camera pass the counts as recorded and an `SCMOSCamera` with its
  offset, gain and read noise: `fit` converts them.
- **A background subtracted before the fit.** Do not subtract one from the images. Its noise
  stays in the data, and an `IdealCamera` fit does not know of it: with 5 photons per pixel
  subtracted and 1 left, simulated spots of 300 photons scattered 1.4 times as far as `σ_x` said,
  and every p-value was below 0.01. `fit` warns when it finds negative counts. If only
  subtracted data are left, add the background back; the fitted `bg` then includes it.
- **EMCCD cameras.** The electron multiplication adds noise that neither camera type holds: on
  photoelectrons, simulated spots scattered 1.4 times as far as `σ_x` said and nearly every p-value
  was below 0.01. Give an `IdealCamera` fit half the photoelectrons. The uncertainties of the
  positions are then right (within 2 % in the same simulations); `photons`, `bg` and their
  uncertainties come out halved, so double them.
- **Dead and hot pixels of an sCMOS camera.** Mark them with 0 or `NaN` in the gain map or in the
  map of the quantum efficiency (`qe`). A value that is not finite in the map of the offset or the
  read noise marks its pixel too. The fit leaves such a pixel out, whatever it recorded, and the
  uncertainties say what that costs. A ROI with more than half of its pixels left out has no fit: a
  p-value of 0 and infinite uncertainties. The fit has no other use for the quantum efficiency, so
  one number for the whole chip marks no pixel.
- **The corners.** `x_corners` and `y_corners` are the column and the row, counted from 1, of each
  ROI's first pixel on the camera. Positions are in the camera's own microns: the center of
  column `c` is at `camera.pixel_edges_x[1] + (c - 0.5) * pixel_size`, and that first edge is 0
  unless the camera is a crop built with its place on the sensor. The pixels must be evenly
  spaced; `fit` refuses a camera whose are not.

```julia
using GaussMLE

# Camera provides pixel_size for unit conversion
camera = IdealCamera(0:1023, 0:1023, 0.1)  # 100nm pixels

# In place of your array: 100 simulated ROIs of 11×11 pixels, in photoelectrons, [y, x, roi]
data = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 100, roi_size = 11).data
n_rois = size(data, 3)

# Dummy corners deliberately place all ROIs at the same camera position (1,1)
batch = ROIBatch(
    data,
    ones(Int32, n_rois),       # x_corners: all at column 1
    ones(Int32, n_rois),       # y_corners: all at row 1
    collect(Int32, 1:n_rois),  # frame_indices: 1, 2, 3, ...
    camera
)

# Fit with proper unit handling
fitter = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))
smld, info = fit(batch, fitter)

# Results in microns in camera coordinates
println("Position: ($(smld.emitters[1].x), $(smld.emitters[1].y)) μm")
```

!!! note "When corners matter"
    Results use camera coordinates for both camera types, so real corners are required to preserve sensor positions. Dummy (1,1) corners deliberately place all ROIs at the same sensor location. For sCMOS cameras, real corners are also required to index the pixel-specific variance map.

### Creating ROIBatch from Known Positions

You can also create ROIBatch manually with specific corner positions:

```julia
using GaussMLE

# Create camera model (65nm pixels)
camera = IdealCamera(0:2047, 0:2047, 0.065)

# In place of your ROIs and the corners at which you cut them
n_rois = 100
data = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois, roi_size = 11).data
x_corners = rand(Int32(1):Int32(2038), n_rois)
y_corners = rand(Int32(1):Int32(2038), n_rois)
frame_indices = ones(Int32, n_rois)

# Create ROIBatch with camera and corner positions
batch = ROIBatch(
    data,           # (roi_size, roi_size, n_rois) Float32 array, [y, x, roi]
    x_corners,      # Vector{Int32} - column of each ROI's first pixel on the sensor, from 1
    y_corners,      # Vector{Int32} - row of each ROI's first pixel on the sensor, from 1
    frame_indices,  # Vector{Int32} - frame number for each ROI
    camera          # Camera model
)

# Fit with proper coordinate conversion
fitter = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))
smld, info = fit(batch, fitter)
```

## Generating Test Data

For testing and development, use `generate_roi_batch()`:

```julia
using GaussMLE

# Create camera
camera = IdealCamera(0:1023, 0:1023, 0.1)  # 100nm pixels

# Generate synthetic data with Poisson noise
batch = generate_roi_batch(
    camera,
    GaussianXYNB(0.13f0),  # PSF model (sigma in microns)
    n_rois = 100,
    roi_size = 11
)

# Fit the generated data
fitter = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))
smld, info = fit(batch, fitter)
```

## Performance Tips

- Use `Float32` data for best performance (native GPU type)
- For large datasets, GPU acceleration provides significant speedups
- Choose the simplest PSF model that adequately describes your data

## Next Steps

- Learn about [different models](@ref Models) and when to use them
- Explore [GPU acceleration](@ref "GPU Support") for large datasets
- Check out the [examples](@ref "Basic Fitting Example") for more detailed use cases
