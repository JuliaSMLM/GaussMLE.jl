"""
GaussMLE-specific result types and conversion functions for SMLMData integration.

ROIBatch and SingleROI are imported from SMLMData.jl (the ecosystem standard).
This file contains only GaussMLE-specific types and conversions.
"""

# Extended results type with camera coordinates
struct LocalizationResult{T, P <: PSFModel}
    parameters::Matrix{T}       # ROI coordinates (as before)
    uncertainties::Matrix{T}     # Uncertainties
    covariances::Matrix{T}       # Off-diagonal covariances [σ_xy, σ_xz, σ_yz] (3 x n_fits)
    pvalues::Vector{T}          # Goodness-of-fit p-values

    # Camera coordinates (computed from ROI coords + corners)
    x_camera::Vector{T}         # X position in camera pixels
    y_camera::Vector{T}         # Y position in camera pixels

    # Context
    frame_indices::Vector{Int32}  # Frame index for each fit
    x_roi_corners::Vector{Int32}  # X corners for reference
    y_roi_corners::Vector{Int32}  # Y corners for reference

    psf_model::P
    n_fits::Int
end

# Convert from ROI coordinates to camera coordinates
function roi_to_camera_coords(
        x_roi::T, y_roi::T, x_corner::Int32, y_corner::Int32
    ) where {T}
    # ROI coordinates are 1-indexed (1 = first pixel in ROI)
    # Camera coordinates are 1-indexed (1 = first pixel in camera)
    # Corner is the camera pixel index of the top-left ROI pixel
    return x_corner + x_roi - one(T), y_corner + y_roi - one(T)
end

# Create LocalizationResult from fit results and ROIBatch
function create_localization_result(
        parameters::Matrix{T},
        uncertainties::Matrix{T},
        covariances::Matrix{T},
        pvalues::Vector{T},
        roi_batch::SMLMData.ROIBatch,
        psf_model::P
    ) where {T, P <: PSFModel}

    n_fits = size(parameters, 2)

    # Compute camera coordinates
    x_camera = Vector{T}(undef, n_fits)
    y_camera = Vector{T}(undef, n_fits)

    for i in 1:n_fits
        x_roi = parameters[1, i]
        y_roi = parameters[2, i]
        x_corner = roi_batch.x_corners[i]
        y_corner = roi_batch.y_corners[i]

        x_camera[i], y_camera[i] = roi_to_camera_coords(x_roi, y_roi, x_corner, y_corner)
    end

    return LocalizationResult(
        parameters,
        uncertainties,
        covariances,
        pvalues,
        x_camera,
        y_camera,
        roi_batch.frame_indices,
        roi_batch.x_corners,
        roi_batch.y_corners,
        psf_model,
        n_fits
    )
end

# Iterator interface for LocalizationResult - enables `for fit in result`
function Base.iterate(r::LocalizationResult, state = 1)
    if state > r.n_fits
        return nothing
    end
    fit = (
        parameters = r.parameters[:, state],
        uncertainties = r.uncertainties[:, state],
        covariances = r.covariances[:, state],
        x_camera = r.x_camera[state],
        y_camera = r.y_camera[state],
        frame_index = r.frame_indices[state],
        x_roi_corner = r.x_roi_corners[state],
        y_roi_corner = r.y_roi_corners[state],
        index = state,
    )
    return (fit, state + 1)
end

# Length and indexing support
Base.length(r::LocalizationResult) = r.n_fits
Base.size(r::LocalizationResult) = (r.n_fits,)

function Base.getindex(r::LocalizationResult, i::Int)
    if i < 1 || i > r.n_fits
        throw(BoundsError(r, i))
    end
    return (
        parameters = r.parameters[:, i],
        uncertainties = r.uncertainties[:, i],
        covariances = r.covariances[:, i],
        x_camera = r.x_camera[i],
        y_camera = r.y_camera[i],
        frame_index = r.frame_indices[i],
        x_roi_corner = r.x_roi_corners[i],
        y_roi_corner = r.y_roi_corners[i],
        index = i,
    )
end

# A camera's mean pixel size per axis (x, y), in the float type of its edges. The endpoints
# are subtracted in Float64: small integer edges would overflow.
function _mean_pixel_size(camera)
    return map((camera.pixel_edges_x, camera.pixel_edges_y)) do edges
        T = float(eltype(edges))
        T((Float64(last(edges)) - Float64(first(edges))) / (length(edges) - 1))
    end
end

# The pixel size per axis (x, y) that a single-image fit, its output positions and the
# simulator use: the first pixel's width, or the mean over the sensor where the two differ by
# more than rounding. The first pixel's width carries the rounding of Float32 edges far from
# zero (a crop's), which adds up across the sensor: 6 nm over 1000 pixels of 0.1 µm for edges
# starting at 150 µm. Where they agree it is the size the camera was built with, which a
# SplinePSFModel built at that size recognizes and so does not rebuild its table.
function _pixel_size(camera)
    return map(
        (camera.pixel_edges_x, camera.pixel_edges_y), _mean_pixel_size(camera)
    ) do edges, average
        width = oftype(average, edges[2] - edges[1])
        abs(width - average) <= 2 * eps(average) ? width : average
    end
end

# ===================================================================
# Emitter Conversion Functions - Dispatch on PSF Model Type
# ===================================================================

# Generic dispatcher - routes to appropriate emitter constructor based on PSF model
to_emitter(
    result::LocalizationResult, idx::Int, camera::SMLMData.AbstractCamera; kwargs...
) =
    to_emitter(result.psf_model, result, idx, camera; kwargs...)

# ---- GaussianXYNB: Emitter2DFitGaussMLE (with p-value) ----
function to_emitter(
        ::GaussianXYNB,
        result::LocalizationResult{T},
        idx::Int,
        camera::SMLMData.AbstractCamera;
        dataset::Int = 1,
        track_id::Int = 0,
        id::Int = idx
    ) where {T}
    pixel_size_x, pixel_size_y = _pixel_size(camera)

    # Convert to microns (using camera origin for proper coordinate mapping)
    # Position x=1.0 means center of pixel 1, which is at pixel_edges[1] + pixel_size/2
    # integral_gaussian_1d integrates from i-0.5 to i+0.5, so pixel centers are at integer
    # positions
    x_microns = camera.pixel_edges_x[1] + (result.x_camera[idx] - 0.5f0) * pixel_size_x
    y_microns = camera.pixel_edges_y[1] + (result.y_camera[idx] - 0.5f0) * pixel_size_y

    # Parameter order: [x, y, photons, bg]
    photons = result.parameters[3, idx]
    bg = result.parameters[4, idx]

    # Uncertainties (convert spatial to microns)
    σ_x = result.uncertainties[1, idx] * pixel_size_x
    σ_y = result.uncertainties[2, idx] * pixel_size_y
    # Covariance: H_inv[1,2] in pixels², convert to microns²
    σ_xy = result.covariances[1, idx] * pixel_size_x * pixel_size_y
    σ_photons = result.uncertainties[3, idx]
    σ_bg = result.uncertainties[4, idx]

    # Goodness-of-fit
    pvalue = result.pvalues[idx]

    return Emitter2DFitGaussMLE{T}(
        T(x_microns), T(y_microns),
        photons, bg,
        T(σ_x), T(σ_y), T(σ_xy),
        σ_photons, σ_bg,
        pvalue,
        Int(result.frame_indices[idx]),
        dataset, track_id, id
    )
end

# ---- GaussianXYNBS: Emitter2DFitSigma (with fitted σ) ----
function to_emitter(
        ::GaussianXYNBS,
        result::LocalizationResult{T},
        idx::Int,
        camera::SMLMData.AbstractCamera;
        dataset::Int = 1,
        track_id::Int = 0,
        id::Int = idx
    ) where {T}
    pixel_size_x, pixel_size_y = _pixel_size(camera)

    # Convert to microns (using camera origin for proper coordinate mapping)
    # Position x=1.0 means center of pixel 1, which is at pixel_edges[1] + pixel_size/2
    x_microns = camera.pixel_edges_x[1] + (result.x_camera[idx] - 0.5f0) * pixel_size_x
    y_microns = camera.pixel_edges_y[1] + (result.y_camera[idx] - 0.5f0) * pixel_size_y

    # Parameter order: [x, y, photons, bg, σ]
    photons = result.parameters[3, idx]
    bg = result.parameters[4, idx]
    σ_pixels = result.parameters[5, idx]
    σ_microns = σ_pixels * pixel_size_x  # Convert to microns

    # Uncertainties
    σ_x = result.uncertainties[1, idx] * pixel_size_x
    σ_y = result.uncertainties[2, idx] * pixel_size_y
    # Covariance: H_inv[1,2] in pixels², convert to microns²
    σ_xy = result.covariances[1, idx] * pixel_size_x * pixel_size_y
    σ_photons = result.uncertainties[3, idx]
    σ_bg = result.uncertainties[4, idx]
    σ_σ = result.uncertainties[5, idx] * pixel_size_x  # σ uncertainty in microns

    # Goodness-of-fit
    pvalue = result.pvalues[idx]

    return Emitter2DFitSigma{T}(
        T(x_microns), T(y_microns),
        photons, bg,
        T(σ_microns),
        T(σ_x), T(σ_y), T(σ_xy),
        σ_photons, σ_bg,
        T(σ_σ),
        pvalue,
        Int(result.frame_indices[idx]),
        dataset, track_id, id
    )
end

# ---- GaussianXYNBSXSY: Emitter2DFitSigmaXY (with fitted σx, σy) ----
function to_emitter(
        ::GaussianXYNBSXSY,
        result::LocalizationResult{T},
        idx::Int,
        camera::SMLMData.AbstractCamera;
        dataset::Int = 1,
        track_id::Int = 0,
        id::Int = idx
    ) where {T}
    pixel_size_x, pixel_size_y = _pixel_size(camera)

    # Convert to microns (using camera origin for proper coordinate mapping)
    # Position x=1.0 means center of pixel 1, which is at pixel_edges[1] + pixel_size/2
    x_microns = camera.pixel_edges_x[1] + (result.x_camera[idx] - 0.5f0) * pixel_size_x
    y_microns = camera.pixel_edges_y[1] + (result.y_camera[idx] - 0.5f0) * pixel_size_y

    # Parameter order: [x, y, photons, bg, σx, σy]
    photons = result.parameters[3, idx]
    bg = result.parameters[4, idx]
    σx_pixels = result.parameters[5, idx]
    σy_pixels = result.parameters[6, idx]
    σx_microns = σx_pixels * pixel_size_x
    σy_microns = σy_pixels * pixel_size_y

    # Uncertainties
    σ_x = result.uncertainties[1, idx] * pixel_size_x
    σ_y = result.uncertainties[2, idx] * pixel_size_y
    # Covariance: H_inv[1,2] in pixels², convert to microns²
    σ_xy = result.covariances[1, idx] * pixel_size_x * pixel_size_y
    σ_photons = result.uncertainties[3, idx]
    σ_bg = result.uncertainties[4, idx]
    σ_σx = result.uncertainties[5, idx] * pixel_size_x
    σ_σy = result.uncertainties[6, idx] * pixel_size_y

    # Goodness-of-fit
    pvalue = result.pvalues[idx]

    return Emitter2DFitSigmaXY{T}(
        T(x_microns), T(y_microns),
        photons, bg,
        T(σx_microns), T(σy_microns),
        T(σ_x), T(σ_y), T(σ_xy),
        σ_photons, σ_bg,
        T(σ_σx), T(σ_σy),
        pvalue,
        Int(result.frame_indices[idx]),
        dataset, track_id, id
    )
end

# ---- AstigmaticXYZNB: Emitter3DFit ----
function to_emitter(
        ::AstigmaticXYZNB,
        result::LocalizationResult{T},
        idx::Int,
        camera::SMLMData.AbstractCamera;
        dataset::Int = 1,
        track_id::Int = 0,
        id::Int = idx
    ) where {T}
    return _to_emitter_xyznb(result, idx, camera; dataset, track_id, id)
end

# Shared conversion for models with parameter order [x, y, z, N, bg].
function _to_emitter_xyznb(
        result::LocalizationResult{T},
        idx::Int,
        camera::SMLMData.AbstractCamera;
        dataset::Int,
        track_id::Int,
        id::Int,
        pixel_size = _pixel_size(camera)
    ) where {T}
    pixel_size_x, pixel_size_y = pixel_size

    # Convert x,y to microns (using camera origin for proper coordinate mapping)
    # Position x=1.0 means center of pixel 1, which is at pixel_edges[1] + pixel_size/2
    x_microns = camera.pixel_edges_x[1] + (result.x_camera[idx] - 0.5f0) * pixel_size_x
    y_microns = camera.pixel_edges_y[1] + (result.y_camera[idx] - 0.5f0) * pixel_size_y
    # z is already in microns (axial position uses physical units, not pixels)
    z_microns = result.parameters[3, idx]

    # Parameter order: [x, y, z, photons, bg]
    photons = result.parameters[4, idx]
    bg = result.parameters[5, idx]

    # Uncertainties
    σ_x = result.uncertainties[1, idx] * pixel_size_x
    σ_y = result.uncertainties[2, idx] * pixel_size_y
    σ_z = result.uncertainties[3, idx]  # Already in microns
    # Covariances from Fisher matrix inverse:
    # H_inv[1,2] in pixels², H_inv[1,3] and H_inv[2,3] in pixel×micron
    # Convert all to microns²
    σ_xy = result.covariances[1, idx] * pixel_size_x * pixel_size_y
    σ_xz = result.covariances[2, idx] * pixel_size_x  # pixel×micron → microns²
    σ_yz = result.covariances[3, idx] * pixel_size_y  # pixel×micron → microns²
    σ_photons = result.uncertainties[4, idx]
    σ_bg = result.uncertainties[5, idx]

    # Goodness-of-fit
    pvalue = result.pvalues[idx]

    return Emitter3DFitGaussMLE{T}(
        T(x_microns), T(y_microns), T(z_microns),
        photons, bg,
        T(σ_x), T(σ_y), T(σ_z), T(σ_xy), T(σ_xz), T(σ_yz),
        σ_photons, σ_bg,
        pvalue,
        Int(result.frame_indices[idx]),
        dataset, track_id, id
    )
end

# ===================================================================
# Unified to_smld - Uses dispatch automatically
# ===================================================================

"""
    to_smld(result::LocalizationResult, roi_batch::ROIBatch; kwargs...)

Convert LocalizationResult to SMLMData.BasicSMLD with appropriate emitter types.

Dispatches to correct emitter constructor based on PSF model:
- GaussianXYNB → Emitter2DFit
- GaussianXYNBS → Emitter2DFitSigma (with σ)
- GaussianXYNBSXSY → Emitter2DFitSigmaXY (with σx, σy)
- AstigmaticXYZNB → Emitter3DFit (with z)
"""
function to_smld(
        result::LocalizationResult,
        roi_batch::SMLMData.ROIBatch;
        dataset::Int = 1,
        metadata::Dict{String, Any} = Dict{String, Any}()
    )
    # Create emitters - dispatch handles emitter type selection
    emitters = [
        to_emitter(result, i, roi_batch.camera; dataset = dataset, id = i)
            for i in 1:result.n_fits
    ]

    # Determine frame range (0 for an empty batch)
    n_frames = maximum(result.frame_indices; init = Int32(0))

    # Add fitting metadata
    metadata["psf_model"] = string(typeof(result.psf_model))
    metadata["n_fits"] = result.n_fits

    # Create BasicSMLD with mixed emitter types (all <: AbstractEmitter)
    return SMLMData.BasicSMLD(
        emitters,
        roi_batch.camera,
        Int(n_frames),
        1,  # n_datasets
        metadata
    )
end
