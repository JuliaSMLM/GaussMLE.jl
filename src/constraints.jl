"""
Parameter constraint system for optimization
"""

# Flexible constraint system
struct ParameterConstraints{N}
    lower::SVector{N, Float32}
    upper::SVector{N, Float32}
    max_step::SVector{N, Float32}
end

# Type alias for convenience
const Params{N} = SVector{N, Float32}

# x, y bounds symmetric about the box: pixel centers are 1..box_size, so the box spans
# 0.5..box_size+0.5, and the bounds reach 1.5 px past each edge.
_default_position_bounds(box_size) = (-1.0f0, Float32(box_size + 2))

# Default constraints for each model
function default_constraints(::GaussianXYNB, box_size)
    lower, upper = _default_position_bounds(box_size)
    return ParameterConstraints{4}(
        Params{4}(lower, lower, 1.0f0, 0.01f0), # lower bounds
        Params{4}(upper, upper, Inf32, Inf32),  # upper bounds
        Params{4}(1.0f0, 1.0f0, Inf32, Inf32)   # max step
    )
end

function default_constraints(::GaussianXYNBS, box_size)
    lower, upper = _default_position_bounds(box_size)
    return ParameterConstraints{5}(
        Params{5}(lower, lower, 1.0f0, 0.01f0, 0.3f0), # lower bounds
        Params{5}(upper, upper, Inf32, Inf32, 5.0f0),  # upper bounds
        Params{5}(1.0f0, 1.0f0, Inf32, Inf32, 0.5f0)   # max step
    )
end

function default_constraints(::GaussianXYNBSXSY, box_size)
    lower, upper = _default_position_bounds(box_size)
    return ParameterConstraints{6}(
        Params{6}(lower, lower, 1.0f0, 0.01f0, 0.3f0, 0.3f0), # lower bounds
        Params{6}(upper, upper, Inf32, Inf32, 5.0f0, 5.0f0),  # upper bounds
        Params{6}(1.0f0, 1.0f0, Inf32, Inf32, 0.5f0, 0.5f0)   # max step
    )
end

function default_constraints(::AstigmaticXYZNB, box_size)
    # Note: x,y in pixels, z in microns (physical units for axial position)
    lower, upper = _default_position_bounds(box_size)
    return ParameterConstraints{5}(
        Params{5}(lower, lower, -1.0f0, 1.0f0, 0.01f0), # lower: z = -1μm
        Params{5}(upper, upper, 1.0f0, Inf32, Inf32),   # upper: z = +1μm
        Params{5}(1.0f0, 1.0f0, 0.1f0, Inf32, Inf32)   # max_step: z = 0.1μm
    )
end

# Default cap on the Levenberg-Marquardt pixel passes of a fit. The Gaussian fits stop once
# converged, most within 10 passes, so the cap binds only on a slow fit: Fisher scoring
# converges linearly where the observed curvature differs from F, as for z at low counts.
# A fit capped before it converges keeps its CRLB and is left out of `n_converged`. In
# simulations of every Gaussian model (2,000 to 20,000 ROIs per condition, Poisson noise
# with sCMOS read noise of 0 to 5 e-), up to 5 % of low-count astigmatic fits (300 to 500
# photons) needed more than 20 passes. At 100, up to 0.3 % of emitters inside the z range
# had not stopped (PSFs at 1e6 photons or more, narrow PSFs, low-count astigmatic fits
# with 5 e- read noise), about half of them within 0.1 CRLB of their maximum; near the
# ends of the z range up to 8.5 % had not. AstigmaticXYZNB and SplinePSFModel apply the
# cap to each of their starts.
_default_iterations(::PSFModel) = 100

_resolve_constraints(constraints::ParameterConstraints, ::PSFModel, box_size) = constraints

function _resolve_constraints(::Nothing, psf_model::PSFModel, box_size)
    return default_constraints(psf_model, box_size)
end

# Positions of the photon count and the background in a model's parameter vector, for the
# models that declare them. A custom model declares nothing by default, so its bounds are
# not checked here (the objective is -Inf wherever the expected count plus read-noise
# variance is negative, so the fit stays defined either way); see the Custom PSF Models
# guide.
_photon_background_indices(::PSFModel) = ()
_photon_background_indices(::Union{GaussianXYNB, GaussianXYNBS, GaussianXYNBSXSY}) = (3, 4)
_photon_background_indices(::AstigmaticXYZNB) = (4, 5)

# Positions of the fitted PSF widths in a model's parameter vector, for the models that fit
# them: a fit whose width ends on a bound is marked (`_mark_pinned_fits!`).
_width_indices(::PSFModel) = ()
_width_indices(::GaussianXYNBS) = (5,)
_width_indices(::GaussianXYNBSXSY) = (5, 6)

# A model's parameters by name, for messages about their bounds; a custom model's are numbered.
_parameter_names(model::PSFModel) = ntuple(k -> "parameter $k", length(model))
_parameter_names(::GaussianXYNB) = ("x", "y", "photons", "background")
_parameter_names(::GaussianXYNBS) = ("x", "y", "photons", "background", "width")
_parameter_names(::GaussianXYNBSXSY) =
    ("x", "y", "photons", "background", "width in x", "width in y")
_parameter_names(::AstigmaticXYZNB) = ("x", "y", "z", "photons", "background")

# Bounds in reverse order, or NaN, leave a parameter no value to take, and a step limit that
# is not positive leaves it no step. The fits then end unconverged: with infinite
# uncertainties when a position or width is concerned, but with finite ones for the photons,
# the background or a step limit. A parameter held fixed takes no step, so its step limit
# does not matter.
function _validate_bounds(constraints::ParameterConstraints, psf_model::PSFModel)
    for (k, name) in enumerate(_parameter_names(psf_model))
        lo, hi, step = constraints.lower[k], constraints.upper[k], constraints.max_step[k]
        lo <= hi || throw(
            ArgumentError(
                "the lower bound of $name must not be above its upper bound, " *
                    "got lower = $lo and upper = $hi"
            )
        )
        lo == hi || step > 0 || throw(
            ArgumentError(
                "the step limit of $name must be positive, got $step " *
                    "(equal lower and upper bounds hold a parameter fixed)"
            )
        )
    end
    return nothing
end

# The fit takes the log of each pixel's expected count plus read-noise variance, which a
# negative photon count or background can make negative, so lower bounds below zero (or
# NaN) are refused before the kernel runs.
function _validate_constraints(
        constraints::ParameterConstraints{N}, psf_model::PSFModel
    ) where {N}
    N == length(psf_model) || throw(
        ArgumentError(
            "constraints for $N parameters given to a model with $(length(psf_model)) " *
                "($(nameof(typeof(psf_model))))"
        )
    )
    _validate_bounds(constraints, psf_model)
    for (n, k) in enumerate(_photon_background_indices(psf_model))
        name = n == 1 ? "photon" : "background"
        lo = constraints.lower[k]
        lo >= 0 || throw(
            ArgumentError("the $name lower bound must be at least 0, got $lo")
        )
    end
    return nothing
end
