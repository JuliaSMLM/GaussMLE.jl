"""
    GaussMLE

Maximum-likelihood fitting of Gaussian PSF models to single-molecule ROIs, on the CPU,
a CUDA GPU, or an AMD GPU with AMDGPU loaded, with Cramér-Rao lower bound uncertainties.
Noise models: Poisson (`IdealCamera`) and sCMOS (`SCMOSCamera`, per-pixel readout noise).

Entry points: `fit` with a `GaussMLEConfig` or keywords; PSF models `GaussianXYNB`,
`GaussianXYNBS`, `GaussianXYNBSXSY`, `AstigmaticXYZNB` and `SplinePSFModel` (a tabulated
3D PSF on CPU or GPU); `generate_roi_batch` for simulated data. Results are
`SMLMData.BasicSMLD` with model-specific emitter types.
"""
module GaussMLE

using KernelAbstractions: KernelAbstractions, @Const, @index, @kernel
using CUDA: CUDA, CUDABackend
using StaticArrays: StaticArrays, @SVector, SMatrix, SVector
using LinearAlgebra: LinearAlgebra
using SpecialFunctions: SpecialFunctions
using SMLMData: SMLMData
using SMLMCore: get_pixel_sizes
using Random: Random
using PrecompileTools: @compile_workload, @setup_workload
using Distributions: Chisq, ccdf, Poisson  # Only import what we need

import StatsAPI: fit  # Extend canonical Julia fit function

# Import commonly used types from SMLMData (ecosystem standard)
using SMLMData: ROIBatch, SingleROI, IdealCamera, SCMOSCamera, @filter,
    AbstractSMLMConfig, AbstractSMLMInfo

import Adapt

# Original modules needed for GaussLib
include("gausslib/GaussLib.jl")
using .GaussLib

# Core modules for refactored API
include("devices.jl")
include("camera_models.jl")
include("psf_models.jl")
include("psf_derivatives.jl")
include("constraints.jl")
include("emitters.jl")  # Custom emitter types with PSF parameters
include("roi_batch.jl")  # ROI batch data structure
include("spline_psf.jl")  # Tabulated 3D PSF on CPU and GPU
include("joint_spline_psf.jl")  # One emitter in two images, a tabulated PSF per image
include("unified_kernel.jl")  # Unified GPU/CPU kernel
include("results.jl")
include("simulator.jl")
include("interface.jl")  # User-facing API
include("joint_fit.jl")  # fit for a pair of ROIBatches (JointSplinePSFModel)
include("precompile.jl")  # First-fit compilation at package precompile time

# Main exports - minimal API for common workflows
# Camera types come from SMLMData (use SMLMData.SCMOSCamera, etc.)
# ROIBatch and SingleROI come from SMLMData (ecosystem standard)
export fit, GaussMLEConfig, GaussMLEFitInfo
export GaussianXYNB, GaussianXYNBS, GaussianXYNBSXSY, AstigmaticXYZNB, SplinePSFModel
export JointSplinePSFModel
export generate_roi_batch

# Export custom emitter types (subtype AbstractEmitter)
export Emitter2DFitGaussMLE, Emitter2DFitSigma, Emitter2DFitSigmaXY, Emitter3DFitGaussMLE
export Emitter3DFitJoint

# Re-export SMLMData types for convenience
export ROIBatch, SingleROI, IdealCamera, SCMOSCamera, @filter

end # module
