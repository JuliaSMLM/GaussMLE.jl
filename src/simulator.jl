"""
Camera-aware simulator with PSF-specific defaults
Generates ROIBatch with appropriate noise models based on camera type
"""

# PSF-specific default parameters, x and y at `center` (pixels)
get_default_params(::Union{GaussianXYNB, GaussianXYNBRect}, center) =
    Float32[center, center, 1000.0, 10.0]
get_default_params(::Union{GaussianXYNBS, GaussianXYNBSRect}, center) =
    Float32[center, center, 1000.0, 10.0, 1.3]
get_default_params(::GaussianXYNBSXSY, center) =
    Float32[center, center, 1000.0, 10.0, 1.3, 1.3]
get_default_params(::AstigmaticXYZNB, center) = Float32[center, center, 0.0, 1000.0, 10.0]

"""
    generate_roi_batch(camera, psf_model; kwargs...) → ROIBatch

Generate synthetic ROI data with camera-appropriate noise.

Supports `GaussianXYNB`, `GaussianXYNBS`, `GaussianXYNBSXSY`, and `AstigmaticXYZNB`.
`SplinePSFModel` is not supported by `generate_roi_batch`, even with `true_params`.

# Arguments
- `camera::AbstractCamera`: Camera model (IdealCamera or SCMOSCamera)
- `psf_model::PSFModel`: PSF model determining parameter structure

# Keywords
- `n_rois = nothing`: Number of ROIs to generate: 100 by default, or one per column of
  `true_params`; a number that differs from the columns throws an `ArgumentError`
- `roi_size::Int = 11`: Size of each ROI (square)
- `true_params::Union{Nothing, Matrix} = nothing`: An `n_params × n_rois` matrix in model
  parameter order (any real element type), or use PSF defaults, centered in the ROI. x/y are
  ROI-local pixels (centers at integers), fitted widths are pixels (x pixels for the one
  width of `GaussianXYNBS`), and astigmatic z is microns. Signal and background use photons
  before sCMOS quantum efficiency is applied; background is per pixel. Parameters that give
  a pixel a negative or non-finite expected count throw an `ArgumentError`
- `corners::Union{Nothing, Matrix{Int32}} = nothing`: ROI corners or auto-generate
- `frame_indices::Union{Nothing, Vector{Int32}} = nothing`: Frame indices or all frame 1
- `xy_variation::Float32 = 1.0`: Position variation (±pixels) when using defaults
- `corner_mode::Symbol = :random`: Corner generation mode (:random, :grid, :clustered)
- `min_spacing::Int = 20`: Requested pixel spacing for grid and best-effort random
  placement; random fallback may violate it. A grid with fewer places on the sensor than
  `n_rois` is used again from its first place. In clustered mode it controls offsets
  around cluster centers.
- `seed::Union{Nothing, Int} = nothing`: Random seed for reproducibility

# Returns
- `ROIBatch`: Complete ROI batch with camera attached, ready for fitting
"""
function generate_roi_batch(
        camera::SMLMData.AbstractCamera,
        psf_model::PSFModel;
        n_rois::Union{Nothing, Integer} = nothing,
        roi_size::Int = 11,
        true_params::Union{Nothing, Matrix} = nothing,
        corners::Union{Nothing, Matrix{Int32}} = nothing,
        frame_indices::Union{Nothing, Vector{Int32}} = nothing,
        xy_variation::Float32 = 1.0f0,
        corner_mode::Symbol = :random,
        min_spacing::Int = 20,
        seed::Union{Nothing, Int} = nothing
    )
    # Set random seed if provided
    !isnothing(seed) && Random.seed!(seed)

    # Convert PSF from microns to pixels for simulation
    psf_pixels = _model_for_camera(psf_model, camera)

    # Generate or validate parameters
    if isnothing(true_params)
        n_rois = Int(something(n_rois, 100))
        true_params = _generate_default_params(
            psf_pixels, n_rois, xy_variation, roi_size
        )
    else
        something(n_rois, size(true_params, 2)) == size(true_params, 2) || throw(
            ArgumentError(
                "n_rois = $n_rois, but true_params has $(size(true_params, 2)) columns, " *
                    "one per ROI"
            )
        )
        n_rois = size(true_params, 2)
    end
    # The PSF functions take parameters of the model's own number type
    true_params = _model_eltype(psf_pixels).(true_params)

    # Generate or validate corners
    camera_size = (
        length(camera.pixel_edges_x) - 1,
        length(camera.pixel_edges_y) - 1,
    )

    if isnothing(corners)
        corners = _generate_corners(n_rois, camera_size, roi_size, corner_mode, min_spacing)
    else
        @assert size(corners) == (2, n_rois) "Corners must be 2×n_rois"

        # Validate that all ROIs fit within camera bounds
        max_x = camera_size[1] - roi_size + 1
        max_y = camera_size[2] - roi_size + 1

        for i in 1:n_rois
            x_corner = corners[1, i]
            y_corner = corners[2, i]

            if x_corner < 1 || x_corner > max_x
                error(
                    "ROI $i: x corner ($x_corner) must be in range [1, $max_x] " *
                        "for ROI size $roi_size on camera width $(camera_size[1])"
                )
            end

            if y_corner < 1 || y_corner > max_y
                error(
                    "ROI $i: y corner ($y_corner) must be in range [1, $max_y] " *
                        "for ROI size $roi_size on camera height $(camera_size[2])"
                )
            end
        end
    end

    # Generate or validate frame indices
    if isnothing(frame_indices)
        frame_indices = ones(Int32, n_rois)
    else
        @assert length(frame_indices) == n_rois "Must have one frame index per ROI"
    end

    # Generate the ROI data with appropriate noise (use pixel-based PSF)
    data = _generate_roi_data(camera, psf_pixels, true_params, corners, roi_size)

    # Create and return ROIBatch (split corners into x_corners and y_corners)
    return ROIBatch(data, corners[1, :], corners[2, :], frame_indices, camera)
end

_model_eltype(::PSFModel{N, T}) where {N, T} = T

"""
Generate default parameters with PSF-specific values and position variation about the center
of the ROI
"""
function _generate_default_params(
        psf_model::PSFModel, n_rois::Int, xy_variation::Float32, roi_size::Int
    )
    base_params = get_default_params(psf_model, (roi_size + 1) / 2)
    n_params = length(base_params)

    # Replicate for all ROIs
    params = Matrix{Float32}(undef, n_params, n_rois)
    for i in 1:n_rois
        params[:, i] = base_params

        # Add position variation only to x,y (first two parameters)
        if xy_variation > 0
            params[1, i] += (rand() - 0.5f0) * 2.0f0 * xy_variation  # x variation
            params[2, i] += (rand() - 0.5f0) * 2.0f0 * xy_variation  # y variation
        end
    end

    return params
end

# Corners a cluster may be centered on, one ROI away from the sensor's edges, or anywhere a
# ROI fits on a sensor too small for that
function _cluster_centers(max_corner::Int, roi_size::Int)
    inner = roi_size:(max_corner - roi_size)
    return isempty(inner) ? (1:max_corner) : inner
end

"""
Generate corners based on specified mode
"""
function _generate_corners(
        n_rois::Int, camera_size::Tuple{Int, Int}, roi_size::Int,
        mode::Symbol, min_spacing::Int
    )
    nx, ny = camera_size
    corners = Matrix{Int32}(undef, 2, n_rois)

    # Ensure ROIs fit within camera
    max_x = nx - roi_size + 1
    max_y = ny - roi_size + 1
    (max_x >= 1 && max_y >= 1) || throw(
        ArgumentError("a ROI of $roi_size pixels does not fit on the $nx×$ny sensor")
    )
    n_rois == 0 && return corners

    if mode == :random
        # Random placement with minimum spacing
        placed = Vector{Tuple{Int, Int}}()
        attempts = 0
        max_attempts = n_rois * 100

        for i in 1:n_rois
            valid = false
            while !valid && attempts < max_attempts
                attempts += 1
                x = rand(1:max_x)
                y = rand(1:max_y)

                # Check minimum spacing
                valid = true
                for (px, py) in placed
                    if abs(x - px) < min_spacing && abs(y - py) < min_spacing
                        valid = false
                        break
                    end
                end

                if valid
                    corners[1, i] = x
                    corners[2, i] = y
                    push!(placed, (x, y))
                end
            end

            # Fallback if spacing constraint too strict
            if !valid
                corners[1, i] = rand(1:max_x)
                corners[2, i] = rand(1:max_y)
            end
        end

    elseif mode == :grid
        # Regular grid pattern
        n_grid = ceil(Int, sqrt(n_rois))
        spacing_x = max(1, min_spacing, (max_x - 1) ÷ n_grid)
        spacing_y = max(1, min_spacing, (max_y - 1) ÷ n_grid)

        # x runs fastest; a sensor with fewer places than ROIs uses them again in order
        places = vec(collect(Iterators.product(1:spacing_x:max_x, 1:spacing_y:max_y)))
        for k in 1:n_rois
            corners[:, k] .= places[mod1(k, length(places))]
        end

    elseif mode == :clustered
        # Clusters of ROIs (simulating multi-emitter regions)
        n_clusters = max(1, n_rois ÷ 10)
        rois_per_cluster = n_rois ÷ n_clusters

        idx = 1
        for c in 1:n_clusters
            # Random cluster center
            cx = rand(_cluster_centers(max_x, roi_size))
            cy = rand(_cluster_centers(max_y, roi_size))

            # Place ROIs around cluster center; the last cluster takes the remainder
            n_here = c == n_clusters ? n_rois - idx + 1 : rois_per_cluster
            for _ in 1:n_here
                offset_x = rand(-min_spacing:min_spacing)
                offset_y = rand(-min_spacing:min_spacing)

                corners[1, idx] = clamp(cx + offset_x, 1, max_x)
                corners[2, idx] = clamp(cy + offset_y, 1, max_y)
                idx += 1
            end
        end
    else
        error("Unknown corner_mode: $mode. Use :random, :grid, or :clustered")
    end

    return corners
end

"""
Generate ROI data with camera-specific noise - dispatches on camera type
"""
function _generate_roi_data(
        camera::SMLMData.IdealCamera, psf_model::PSFModel,
        true_params::Matrix, corners::Matrix{Int32}, roi_size::Int
    )
    n_rois = size(true_params, 2)
    data = zeros(Float32, roi_size, roi_size, n_rois)

    for k in 1:n_rois
        roi = @view data[:, :, k]
        params = @view true_params[:, k]
        _generate_single_roi!(roi, psf_model, params, camera, corners[:, k])
    end

    return data
end

function _generate_roi_data(
        camera::SMLMData.SCMOSCamera, psf_model::PSFModel,
        true_params::Matrix, corners::Matrix{Int32}, roi_size::Int
    )
    n_rois = size(true_params, 2)
    data = zeros(Float32, roi_size, roi_size, n_rois)

    for k in 1:n_rois
        roi = @view data[:, :, k]
        params = @view true_params[:, k]
        _generate_single_roi!(roi, psf_model, params, camera, corners[:, k])
    end

    return data
end

# Poisson counts of `expected` photons detected with quantum efficiency `qe`. A mean that is
# negative or not finite comes from parameters no spot has, and is refused: as a count of 0 it
# would look like a dark pixel.
function _poisson_counts(expected::Real, params, qe = one(expected))
    isfinite(expected) && expected >= 0 || throw(
        ArgumentError(
            "a pixel's expected count is $expected with the parameters $(collect(params)); " *
                "it must be finite and at least 0"
        )
    )
    return rand(Poisson(expected * qe))
end

"""
Generate single ROI with IdealCamera (Poisson noise only)
"""
function _generate_single_roi!(
        roi::AbstractMatrix, psf_model::PSFModel,
        params::AbstractVector, ::SMLMData.IdealCamera,
        corner::AbstractVector
    )
    roi_size = size(roi, 1)

    # Generate expected signal for each pixel
    for j in 1:roi_size, i in 1:roi_size
        expected = _evaluate_psf_pixel(psf_model, i, j, params)

        roi[i, j] = _poisson_counts(expected, params)
    end
    return
end

"""
Generate single ROI with SMLMData.SCMOSCamera (Poisson + readout noise + ADU conversion)
Simulates full camera pipeline: photons → electrons → ADU
"""
function _generate_single_roi!(
        roi::AbstractMatrix, psf_model::PSFModel,
        params::AbstractVector, camera::SMLMData.SCMOSCamera,
        corner::AbstractVector
    )
    roi_size = size(roi, 1)
    x_corner, y_corner = corner

    # Generate expected signal for each pixel
    for j in 1:roi_size, i in 1:roi_size
        expected_photons = _evaluate_psf_pixel(psf_model, i, j, params)

        # Apply QE and Poisson noise (photons → electrons)
        # Calibration maps are (rows, columns) = (y, x), as the camera and the fit index them
        cam_i = i + y_corner - 1
        cam_j = j + x_corner - 1
        qe = camera.qe isa Number ? camera.qe : camera.qe[cam_i, cam_j]
        # A pixel marked dead in the map (`_live_pixels`) detects nothing
        camera.qe isa Number || _positive_finite(qe) || (qe = zero(qe))
        signal_electrons = Float32(_poisson_counts(expected_photons, params, qe))

        # Add readout noise (Gaussian, in electrons)
        readnoise = camera.readnoise isa Number ? camera.readnoise :
            camera.readnoise[cam_i, cam_j]
        total_electrons = signal_electrons + randn(Float32) * readnoise

        # Convert to ADU
        gain = camera.gain isa Number ? camera.gain : camera.gain[cam_i, cam_j]
        offset = camera.offset isa Number ? camera.offset : camera.offset[cam_i, cam_j]
        roi[i, j] = total_electrons / gain + offset
    end
    return
end

"""
Evaluate PSF at a single pixel - dispatches on PSF model type
"""
function _evaluate_psf_pixel(psf::GaussianXYNB, i::Int, j::Int, params::AbstractVector)
    x, y, photons, bg = params
    psf_x = integral_gaussian_1d(j, x, psf.σ)
    psf_y = integral_gaussian_1d(i, y, psf.σ)
    return bg + photons * psf_x * psf_y
end

function _evaluate_psf_pixel(::GaussianXYNBS, i::Int, j::Int, params::AbstractVector)
    x, y, photons, bg, σ = params
    psf_x = integral_gaussian_1d(j, x, σ)
    psf_y = integral_gaussian_1d(i, y, σ)
    return bg + photons * psf_x * psf_y
end

function _evaluate_psf_pixel(::GaussianXYNBSXSY, i::Int, j::Int, params::AbstractVector)
    x, y, photons, bg, σx, σy = params
    psf_x = integral_gaussian_1d(j, x, σx)
    psf_y = integral_gaussian_1d(i, y, σy)
    return bg + photons * psf_x * psf_y
end

_evaluate_psf_pixel(
    psf::Union{GaussianXYNBRect, GaussianXYNBSRect}, i::Int, j::Int, params::AbstractVector
) = evaluate_psf(psf, i, j, Params{length(psf)}(params))

function _evaluate_psf_pixel(psf::AstigmaticXYZNB, i::Int, j::Int, params::AbstractVector)
    x, y, z, photons, bg = params

    # Width calculation based on z position
    αx = compute_alpha((z - psf.γ), psf.Ax, psf.Bx, psf.d)
    αy = compute_alpha((z + psf.γ), psf.Ay, psf.By, psf.d)
    σx = psf.σx₀ * sqrt(αx)
    σy = psf.σy₀ * sqrt(αy)

    psf_x = integral_gaussian_1d(j, x, σx)
    psf_y = integral_gaussian_1d(i, y, σy)
    return bg + photons * psf_x * psf_y
end
