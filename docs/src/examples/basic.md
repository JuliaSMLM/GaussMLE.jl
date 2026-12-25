# Basic Fitting Example

This example demonstrates the most common use case: fitting Gaussian blobs with a fixed PSF width using the `GaussianXYNB` model.

## Running the Example

The complete example is available in `examples/basic_fitting.jl`. Run it from the repository root using the active project:

```bash
julia --project examples/basic_fitting.jl
```

The other short scripts use the same command with `scmos_camera.jl`, `gpu_acceleration.jl`, or `astigmatic_3d.jl`. They use `smld, info = fit(data, fitter)` and select devices with `backend`. The sCMOS example fits an `ROIBatch` with a calibrated camera; the GPU comparison needs functional CUDA or AMDGPU. When CUDA is unavailable, the GPU script loads AMDGPU if it is in the active environment.

## Step-by-Step Walkthrough

### Setup and Imports

```julia
using GaussMLE
using Statistics
```

### Creating a Fitter

```julia
# Create fitter with default settings
# - GaussianXYNB(0.13f0): fixed PSF width of 130nm
# - Auto backend selection (GPU if available)
# - Levenberg-Marquardt fits that stop once converged (at most 100 pixel passes)
fitter = GaussMLEConfig()

# Or with explicit configuration
fitter = GaussMLEConfig(
    psf_model = GaussianXYNB(0.13f0),  # sigma = 130nm in microns
    backend = :cpu,                      # Force CPU
    iterations = 100                     # cap on pixel passes (the default)
)
```

### Preparing Data

GaussMLE expects data as a 3D array with dimensions `(roi_size, roi_size, n_rois)`, the first index
y (row) and the second x (column), in photoelectrons:

```julia
# Example: 100 simulated ROIs of 11x11 pixels each, in place of your own array
camera = IdealCamera(64, 64, 0.1)  # 100 nm pixels
data = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 100, roi_size = 11).data
```

For real data, each ROI should contain a single fluorescent emitter centered approximately in the
ROI. [Wrapping an Array in ROIBatch](@ref) says how to pass your camera, how to convert its counts
to photoelectrons, and how to give each ROI its place on the sensor. A plain array, as here, is
taken as 0.1 μm pixels, and each position is within its own ROI.

### Fitting the Data

```julia
# Perform the fitting
smld, info = fit(data, fitter)

println("Fitted $(length(smld.emitters)) localizations")
```

### Accessing Results

The `fit()` function returns a tuple `(smld, info)` where `smld` is a `SMLMData.BasicSMLD` containing emitter objects:

```julia
# Extract position arrays
x_positions = [e.x for e in smld.emitters]
y_positions = [e.y for e in smld.emitters]

# Extract photometry
photons = [e.photons for e in smld.emitters]
backgrounds = [e.bg for e in smld.emitters]

# Extract uncertainties (CRLB)
precisions_x = [e.σ_x for e in smld.emitters]
precisions_y = [e.σ_y for e in smld.emitters]

# Display statistics
println("Mean position: ($(round(mean(x_positions), digits=2)), $(round(mean(y_positions), digits=2))) microns")
println("Mean photons: $(round(mean(photons), digits=1))")
println("Mean precision: $(round(mean(precisions_x)*1000, digits=1)) nm")
```

## Complete Working Example

```julia
using GaussMLE
using Statistics

# ROIBatch typically comes from SMLMBoxer.jl (extracts ROIs from raw movie frames)
# For testing, simulate ROIs with generate_roi_batch():
println("Generating synthetic data...")
camera = IdealCamera(64, 64, 0.1)  # 100 nm pixels
data = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 100, roi_size = 11).data

# Create fitter with PSF model (sigma from PSF calibration)
println("Creating fitter with 130nm PSF width...")
fitter = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))

# Fit
println("Fitting $(size(data, 3)) ROIs...")
smld, info = fit(data, fitter)

# Display results
println("\n=== Results ===")
println("Type: BasicSMLD")
println("Fitted: $(length(smld.emitters)) localizations")

# Extract statistics
x_positions = [e.x for e in smld.emitters]
y_positions = [e.y for e in smld.emitters]
photons = [e.photons for e in smld.emitters]
backgrounds = [e.bg for e in smld.emitters]
precisions_x = [e.σ_x for e in smld.emitters]

println("Mean position: ($(round(mean(x_positions), digits=2)), $(round(mean(y_positions), digits=2))) microns")
println("Mean photons: $(round(mean(photons), digits=1))")
println("Mean background: $(round(mean(backgrounds), digits=1))")
println("Mean precision: $(round(mean(precisions_x)*1000, digits=1)) nm")
```

## Understanding the Results

### Emitter2DFitGaussMLE Fields

Each emitter in `smld.emitters` is an `Emitter2DFitGaussMLE` containing:

| Field | Description | Units |
|-------|-------------|-------|
| `x`, `y` | Fitted position | microns |
| `photons` | Total signal | photons (IdealCamera), electrons (sCMOS) |
| `bg` | Background level | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `σ_x`, `σ_y` | Position uncertainty (CRLB) | microns |
| `σ_xy` | Position covariance (off-diagonal of Fisher matrix inverse) | microns² |
| `σ_photons` | Signal uncertainty | photons (IdealCamera), electrons (sCMOS) |
| `σ_bg` | Background uncertainty | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `pvalue` | Goodness-of-fit p-value (Pearson χ² statistic, df = pixels − fitted parameters) | 0-1 |
| `frame` | Frame number | integer |
| `dataset`, `track_id`, `id` | Metadata fields | integer |

### Quality Filtering with @filter

Use SMLMData's `@filter` macro for quality control:

```julia
using GaussMLE

smld, info = fit(data, fitter)

# Filter by precision and photon count
good = @filter(smld, σ_x < 0.020 && photons > 500)

# Filter by multiple criteria
precise = @filter(smld, σ_x < 0.015 && σ_y < 0.015 && bg < 50)

println("Kept $(length(good.emitters)) / $(length(smld.emitters)) localizations")
```

## Using ROIBatch for Real Data

In a typical SMLM pipeline, `ROIBatch` comes from SMLMBoxer.jl which detects candidates and extracts ROIs from raw movie frames:

```
Raw Movie → SMLMBoxer.jl → ROIBatch → GaussMLE.fit() → BasicSMLD → Analysis
```

For testing with proper coordinate handling:

```julia
using GaussMLE

# Create camera model (100nm pixels)
camera = IdealCamera(0:1023, 0:1023, 0.1)

# Generate synthetic data with proper camera model
batch = generate_roi_batch(
    camera,
    GaussianXYNB(0.13f0),  # PSF model
    n_rois = 100,
    roi_size = 11
)

# Fit with proper coordinate conversion
fitter = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))
smld, info = fit(batch, fitter)

# Positions are now in camera coordinates (microns)
x_positions = [e.x for e in smld.emitters]
println("X range: $(extrema(x_positions)) microns")
```

## Performance Optimization

### Use Float32

```julia
# Float32 is faster and sufficient precision
data = Float32.(data)
```

### Batch Processing for Large Datasets

```julia
# For GPU: configure batch size based on memory
fitter = GaussMLEConfig(
    backend = :gpu,
    batch_size = 10_000
)

# Fit large dataset
large_data = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 100_000).data
@time smld, info = fit(large_data, fitter)
```

### Timing Comparison

The first two fits of a model in a session compile it, so run them before you time a backend:

```julia
using GaussMLE

camera = IdealCamera(64, 64, 0.1)
data = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 10_000).data
warm_up(fitter) = foreach(_ -> fit(data, fitter), 1:2)

# CPU timing
fitter_cpu = GaussMLEConfig(backend = :cpu)
warm_up(fitter_cpu)
t_cpu = @elapsed fit(data, fitter_cpu)
println("CPU: $(round(10_000/t_cpu)) fits/second")

# GPU timing (if available)
fitter_gpu = GaussMLEConfig(backend = :gpu)
warm_up(fitter_gpu)
t_gpu = @elapsed fit(data, fitter_gpu)
println("GPU: $(round(10_000/t_gpu)) fits/second")
```

## Practical Considerations

### Choosing ROI Size

The ROI should be large enough to capture the full PSF:

```julia
# Rule of thumb: ROI size >= 4 * PSF_width_in_pixels
# For 130nm PSF with 100nm pixels: PSF = 1.3 pixels
# Minimum ROI: 6 pixels (use 7 or 11 for safety)
```

### Handling Edge Cases

```julia
# Keep fits with finite position uncertainties (off the bounds, Fisher matrix invertible);
# info.n_converged counts the fits that converged
good_emitters = filter(e -> isfinite(e.σ_x) && isfinite(e.σ_y), smld.emitters)
println("Fits with a position: $(length(good_emitters)) / $(length(smld.emitters))")
```

Be careful with a cut on `pvalue`: real spots are not exactly Gaussian, so it drops the brightest
ones first, even where their positions are right. See [Checking Fit Quality](@ref).

## Next Steps

- Try the [PSF Width Fitting](@ref "PSF Width Fitting Example") example for variable PSF scenarios
- Learn about [GPU Support](@ref) for larger datasets
- See the [API Reference](@ref) for all options
