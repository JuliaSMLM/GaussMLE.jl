# Bounds in reverse order, NaN bounds, and step limits that are not positive are refused by
# name. They were accepted: with a position or a width reversed every fit came back with
# infinite uncertainties, and with the photons or the background reversed, or with such a step
# limit, unconverged fits came back with finite ones.
using Test, GaussMLE, SMLMData

# A model of a package user that declares nothing about its parameters
struct UnnamedModel <: GaussMLE.PSFModel{4, Float32} end

@testset "Order of the bounds and sign of the step limits" begin
    setk(v, x, k) = Base.setindex(v, Float32(x), k)
    function changed(c::GaussMLE.ParameterConstraints{N}, k; lo, hi, step) where {N}
        return GaussMLE.ParameterConstraints{N}(
            setk(c.lower, lo, k), setk(c.upper, hi, k), setk(c.max_step, step, k)
        )
    end
    camera = SMLMData.IdealCamera(64, 64, 0.1f0)
    xyn = ("x", "y", "photons", "background")
    models = (
        (GaussianXYNB(0.13f0), xyn),
        (GaussianXYNBS(), (xyn..., "width")),
        (GaussianXYNBSXSY(), (xyn..., "width in x", "width in y")),
        (
            AstigmaticXYZNB{Float32}(0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.2, 0.5),
            ("x", "y", "z", "photons", "background"),
        ),
    )

    @testset "$(nameof(typeof(model)))" for (model, names) in models
        batch = generate_roi_batch(camera, model; n_rois = 2, roi_size = 11)
        given = GaussMLE.default_constraints(model, 11)
        refit(c) = fit(batch; psf_model = model, backend = :cpu, constraints = c)
        @test length(refit(given)[1].emitters) == 2
        for (k, name) in enumerate(names)
            for (lo, hi) in ((3.25, 2.5), (NaN, 2.5), (2.5, NaN))
                bad = changed(given, k; lo, hi, step = 1)
                @test_throws ArgumentError refit(bad)
                @test_throws "lower bound of $name must not be above its upper bound, " *
                    "got lower = $(Float32(lo)) and upper = $(Float32(hi))" refit(bad)
            end
            for step in (-0.5, 0, NaN)
                bad = changed(given, k; lo = given.lower[k], hi = given.upper[k], step)
                @test_throws ArgumentError refit(bad)
                @test_throws "step limit of $name must be positive, got $(Float32(step))" refit(bad)
            end
        end
    end

    @testset "a parameter held fixed needs no step limit" begin
        model = GaussianXYNB(0.13f0)
        batch = generate_roi_batch(camera, model; n_rois = 2, roi_size = 11)
        given = GaussMLE.default_constraints(model, 11)
        held(step) = fit(
            batch; psf_model = model, backend = :cpu,
            constraints = changed(given, 4; lo = 10, hi = 10, step)
        )[1].emitters
        for (a, b) in zip(held(0), held(1))
            @test a.bg == b.bg == 10 && a.σ_bg == b.σ_bg == 0
            @test (a.x, a.y, a.photons, a.σ_x) == (b.x, b.y, b.photons, b.σ_x)
            @test isfinite(a.σ_x)
        end
    end

    @testset "a custom model's parameters go by number" begin
        c = GaussMLE.default_constraints(GaussianXYNB(0.13f0), 11)
        @test GaussMLE._validate_constraints(c, UnnamedModel()) === nothing
        @test_throws "lower bound of parameter 2 must not be above" GaussMLE._validate_constraints(
            changed(c, 2; lo = 1, hi = -1, step = 1), UnnamedModel()
        )
    end
end
