# API Reference

```@docs
GaussMLE
```

```@index
```

## Main Types and Functions

### Fitter and Fitting

```@docs
GaussMLEConfig
fit
GaussMLEFitInfo
```

### PSF Models

```@docs
GaussMLE.PSFModel
GaussianXYNB
GaussianXYNBS
GaussianXYNBSXSY
AstigmaticXYZNB
SplinePSFModel
JointSplinePSFModel
```

### Custom Emitter Types

GaussMLE defines custom emitter types that extend `SMLMData.AbstractEmitter` with additional fields for fitted PSF parameters and goodness-of-fit metrics.

```@docs
Emitter2DFitGaussMLE
Emitter2DFitSigma
Emitter2DFitSigmaXY
Emitter3DFitGaussMLE
Emitter3DFitJoint
```

### Data Structures

ROI data structures are provided by SMLMData.jl and re-exported for convenience:

- `ROIBatch` - Batch of ROIs with camera and position information
- `SingleROI` - Single ROI; wrap it in `ROIBatch([roi], camera)` before fitting

### Simulation

```@docs
generate_roi_batch
```

### Device Management

Device selection is controlled via the `backend` keyword argument to `GaussMLEConfig`:

- `:auto` - Automatically select the backend (default)
- `:cpu` - Force CPU execution
- `:gpu` - Error immediately without a functional CUDA or loaded AMD GPU; otherwise wait
  up to `gpu_timeout`

`SplinePSFModel` follows the same rules as the Gaussian models on CPU and GPU.

Example:
```julia
fitter = GaussMLEConfig(backend = :gpu)  # Use GPU
fitter = GaussMLEConfig(backend = :cpu)  # Force CPU
```

### Constraints

Parameter constraints can be configured via the `constraints` keyword argument to `GaussMLEConfig`. Default constraints are automatically generated based on the PSF model and ROI size.

`fit` throws an `ArgumentError` that names the parameter and the values when a lower bound is
above its upper bound, when a bound is NaN, or when a step limit is not positive. Equal lower
and upper bounds hold a parameter fixed.

For `SplinePSFModel`, custom z bounds are intersected with `model.z_range`; an empty
intersection throws `ArgumentError`.

## Camera Models

Camera models are defined in SMLMData.jl. GaussMLE uses these types:

- `SMLMData.IdealCamera` - Poisson noise only (no readout noise)
- `SMLMData.SCMOSCamera` - Poisson + per-pixel readout noise variance

See [SMLMData.jl documentation](https://github.com/JuliaSMLM/SMLMData.jl) for camera type details.

## Output Format

Matrix input returns `(emitter, info)` for one ROI. Stack or `ROIBatch` input returns `(smld, info)` where `smld` is a `SMLMData.BasicSMLD` containing:

- `emitters::Vector{<:AbstractEmitter}` - Fitted emitter objects (type depends on PSF model)
- `camera::AbstractCamera` - The `ROIBatch`'s camera. For a stack given as an array it is an
  `IdealCamera` of the fit's pixel size that only sets the units, also when `variance_map` gave
  the fit read noise
- `n_frames::Int` - The highest frame number among the ROIs, not a count of frames: 102 for a block
  of the two frames 101 and 102
- `n_datasets::Int` - Number of datasets

### Emitter Type Dispatch

| PSF Model | Emitter Type |
|-----------|--------------|
| `GaussianXYNB` | `Emitter2DFitGaussMLE` |
| `GaussianXYNBS` | `Emitter2DFitSigma` |
| `GaussianXYNBSXSY` | `Emitter2DFitSigmaXY` |
| `AstigmaticXYZNB` | `Emitter3DFitGaussMLE` |
| `SplinePSFModel` | `Emitter3DFitGaussMLE` |
| `JointSplinePSFModel` | `Emitter3DFitJoint` |
