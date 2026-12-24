# Values, uncertainties and p-values of the Gaussian models against a model written here, not
# taken from GaussMLE (Float64 error-function pixel integrals in microns, Fisher matrix by
# central differences), and against the scatter of 4,000 simulated fits, in two cases where
# they were wrong:
# - pixels that are not square: a width was converted with the x pixel size along y too, and
#   on 0.1313 x 0.1258 um pixels the astigmatic z came out up to 29 nm off;
# - a parameter held fixed (equal bounds): it counted as estimated, and the photon scatter was
#   0.87 of the reported uncertainty with the width held and 0.89 with the background held.
using Test, GaussMLE, SMLMData, Random, Statistics, LinearAlgebra, StaticArrays
using SMLMSim: poisson_noise
using Distributions: Chisq, ccdf
using SpecialFunctions: erf

const BOX = 13
const CALIBRATION = (0.13, 0.14, 0.05, -0.05, 0.01, -0.01, 0.15, 0.4)

# Share of a Gaussian at `c`, `σ` wide, on pixel k of size a (pixel 1 starts at 0), microns
share(k, c, σ, a) = (erf((k * a - c) / (sqrt(2) * σ)) - erf(((k - 1) * a - c) / (sqrt(2) * σ))) / 2

# Widths in x and y of each model at its parameters p (the model's order, all in microns)
two_widths(::GaussianXYNB, p) = (0.13, 0.13)
two_widths(::GaussianXYNBS, p) = (p[5], p[5])
two_widths(::GaussianXYNBSXSY, p) = (p[5], p[6])
function two_widths(::AstigmaticXYZNB, p)
    σx, σy, Ax, Ay, Bx, By, γ, d = CALIBRATION
    root(u, A, B) = sqrt(1 + u^2 + A * u^3 + B * u^4)
    return σx * root((p[3] - γ) / d, Ax, Bx), σy * root((p[3] + γ) / d, Ay, By)
end
light(model, p) = model isa AstigmaticXYZNB ? (p[4], p[5]) : (p[3], p[4])

function expected(model, p, (px, py))
    σx, σy = two_widths(model, p)
    N, bg = light(model, p)
    return [
        bg + N * share(j, p[1], σx, px) * share(i, p[2], σy, py)
            for i in 1:BOX, j in 1:BOX
    ]
end

# Cramér-Rao bound (covariance) of the parameters `free`, the others known
function bound(model, p, pixel, free = eachindex(p))
    slopes = map(free) do k
        h = 1.0e-4 * max(abs(p[k]), 0.1)
        up, down = copy(p), copy(p)
        up[k] += h
        down[k] -= h
        (expected(model, up, pixel) .- expected(model, down, pixel)) ./ 2h
    end
    mu = expected(model, p, pixel)
    return inv([sum(a .* b ./ mu) for a in slopes, b in slopes])
end

values(::GaussianXYNB) = (:x, :y, :photons, :bg)
values(::GaussianXYNBS) = (:x, :y, :photons, :bg, :σ)
values(::GaussianXYNBSXSY) = (:x, :y, :photons, :bg, :σx, :σy)
values(::AstigmaticXYZNB) = (:x, :y, :z, :photons, :bg)
column(smld, name) = Float64[getfield(e, name) for e in smld.emitters]

function noisy_batch(model, p, camera, pixel, n)
    mu = expected(model, p, pixel)
    data = Array{Float32}(undef, BOX, BOX, n)
    for k in 1:n
        data[:, :, k] .= poisson_noise(mu)
    end
    ones32 = ones(Int32, n)
    return ROIBatch(data, ones32, ones32, ones32, camera)
end

# Bias, reported uncertainty against the bound, and scatter of n fits; `free` are fitted
function check_fits(model, p, pixel, free, constraints; n = 4000)
    camera = IdealCamera(32, 32, pixel)
    batch = noisy_batch(model, p, camera, pixel, n)
    smld, info = fit(batch; psf_model = model, backend = :cpu, constraints)
    @test info.n_converged >= 0.995 * n
    C = bound(model, p, pixel, free)
    for (c, k) in enumerate(free)
        name = values(model)[k]
        fitted, reported = column(smld, name), column(smld, Symbol(:σ_, name))
        sd = sqrt(C[c, c])
        @testset "$name" begin
            @test abs(mean(fitted) - p[k]) < 0.1 * sd
            @test median(reported) ≈ sd rtol = 0.02
            @test std(fitted) / median(reported) ≈ 1 atol = 0.05
        end
    end
    @test 0.035 < mean(column(smld, :pvalue) .< 0.05) < 0.065
    return smld
end

const ASTIG = AstigmaticXYZNB{Float32}(CALIBRATION...)
const TRUTHS = (
    (GaussianXYNB(0.13f0), [0.85, 0.8, 2000.0, 10.0]),
    (GaussianXYNBS(), [0.85, 0.8, 2000.0, 10.0, 0.13]),
    (GaussianXYNBSXSY(), [0.85, 0.8, 2000.0, 10.0, 0.13, 0.15]),
    (ASTIG, [0.85, 0.8, 0.0, 2000.0, 10.0]),
    (ASTIG, [0.85, 0.8, 0.3, 2000.0, 10.0]),
)

@testset "Pixels that are not square" begin
    pixel = (0.1313, 0.1258)
    Random.seed!(11)
    for (model, p) in TRUTHS
        @testset "$(nameof(typeof(model)))" begin
            check_fits(model, p, pixel, eachindex(p), nothing)
        end
    end

    @testset "sCMOS camera" begin
        # Noise-free images: the fit ends at the truth
        camera = SCMOSCamera(32, 32, pixel, 1.0)
        for (model, p) in TRUTHS
            data = Float32.(expected(model, p, pixel))
            one32 = ones(Int32, 1)
            batch = ROIBatch(reshape(data, BOX, BOX, 1), one32, one32, one32, camera)
            e = only(first(fit(batch; psf_model = model, backend = :cpu)).emitters)
            sd = sqrt.(diag(bound(model, p, pixel)))
            @test all(
                abs(getfield(e, name) - p[k]) < 0.05 * sd[k]
                    for (k, name) in enumerate(values(model))
            )
        end
    end

    @testset "simulated ROIs" begin
        # The generator's mean image is the independent one (4,000 ROIs, 5 standard errors)
        n = 4000
        camera = IdealCamera(32, 32, pixel)
        for (model, p) in TRUTHS
            params = copy(p)
            params[1:2] .= p[1:2] ./ pixel .+ 0.5
            length(p) >= 5 && !(model isa AstigmaticXYZNB) && (params[5] /= pixel[1])
            length(p) == 6 && (params[6] /= pixel[2])
            batch = generate_roi_batch(
                camera, model; roi_size = BOX, true_params = repeat(params, 1, n), n_rois = n
            )
            mu = expected(model, p, pixel)
            @test all(abs.(dropdims(mean(batch.data; dims = 3); dims = 3) .- mu) .< 5 .* sqrt.(mu ./ n))
        end
    end

    @testset "a custom model that converts only square pixels is refused" begin
        struct SquareOnly <: GaussMLE.PSFModel{4, Float32} end
        GaussMLE.to_pixel_units(m::SquareOnly, ::Real) = m
        @test GaussMLE._model_for_camera(SquareOnly(), IdealCamera(32, 32, 0.1)) isa SquareOnly
        @test_throws ArgumentError GaussMLE._model_for_camera(
            SquareOnly(), IdealCamera(32, 32, pixel)
        )
        # The rounding of Float32 pixel edges far from zero is not a pixel shape
        edges = Float32.(150 .+ 0.1 .* (0:32))
        crop = IdealCamera(edges, Float32.(90 .+ 0.1 .* (0:32)))
        @test GaussMLE._model_for_camera(GaussianXYNB(0.13f0), crop) isa GaussianXYNB
    end
end

@testset "Parameters held fixed" begin
    pixel = (0.1, 0.1)
    # Bounds of the default constraints with parameter k held at `at` (pixels, photons, um)
    function holding(model, held::Pair...)
        c = GaussMLE.default_constraints(model, BOX)
        lower, upper = collect(c.lower), collect(c.upper)
        for (k, at) in held
            lower[k] = upper[k] = at
        end
        return GaussMLE.ParameterConstraints{length(lower)}(lower, upper, c.max_step)
    end
    Random.seed!(12)
    cases = (
        ("width", TRUTHS[2]..., (5 => 1.3,)),
        ("background", TRUTHS[1]..., (4 => 10.0,)),
        ("position", TRUTHS[1]..., (1 => 9.0, 2 => 8.5)),
        ("height", TRUTHS[5]..., (3 => 0.3,)),
    )
    for (what, model, p, held) in cases
        @testset "$what" begin
            fixed = first.(held)
            free = setdiff(eachindex(p), fixed)
            smld = check_fits(model, p, pixel, free, holding(model, held...))
            # A known value has no uncertainty and no covariance with the others
            for k in fixed
                name = values(model)[k]
                @test all(≈(p[k]; atol = 1.0e-6), column(smld, name))
                @test all(iszero, column(smld, Symbol(:σ_, name)))
            end
            1 in fixed && @test all(iszero, column(smld, :σ_xy))
        end
    end

    @testset "a held width is the model of fixed width" begin
        # Same spots, same model written two ways: same uncertainties and p-values
        model, p = TRUTHS[2]
        batch = noisy_batch(model, p, IdealCamera(32, 32, 0.1), pixel, 200)
        held, _ = fit(batch; psf_model = model, backend = :cpu, constraints = holding(model, 5 => 1.3))
        plain, _ = fit(batch; psf_model = GaussianXYNB(0.13f0), backend = :cpu)
        for name in (:x, :y, :photons, :σ_x, :σ_y, :σ_photons, :σ_bg, :pvalue)
            @test column(held, name) ≈ column(plain, name) rtol = 1.0e-3
        end
        # p-value by hand: 165 = 169 pixels - 4 fitted parameters
        e = first(held.emitters)
        mu = expected(model, [e.x, e.y, e.photons, e.bg, e.σ], pixel)
        pearson = sum(abs2.(batch.data[:, :, 1] .- mu) ./ mu)
        @test e.pvalue ≈ ccdf(Chisq(165), pearson) rtol = 1.0e-3
    end

    @testset "a held parameter without information leaves the others finite" begin
        # Both widths symmetric about z = 0: no information about z there
        model = AstigmaticXYZNB{Float32}(0.13, 0.13, 0, 0, 0, 0, 0, 0.4)
        flat = [0.85, 0.8, 2000.0, 10.0]
        batch = noisy_batch(GaussianXYNB(0.13f0), flat, IdealCamera(32, 32, 0.1), pixel, 1)
        e = only(first(fit(batch; psf_model = model, backend = :cpu, constraints = holding(model, 3 => 0.0))).emitters)
        sd = sqrt.(diag(bound(GaussianXYNB(0.13f0), flat, pixel)))
        @test e.σ_z == 0
        @test [e.σ_x, e.σ_y, e.σ_photons, e.σ_bg] ≈ sd rtol = 0.1
    end
end
