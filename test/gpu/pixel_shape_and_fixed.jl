using Test, GaussMLE, SMLMData

# The two cases of test/independent_uncertainties.jl on the GPU: pixels that are not square,
# where GaussianXYNB and GaussianXYNBS reach the kernel as other types, and a parameter held
# fixed. The GPU fits agree with the CPU's, whose values that file checks.
@testset "non-square pixels and fixed parameters on the GPU" begin
    n = 2000
    astig = AstigmaticXYZNB{Float32}(0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.15, 0.4)
    models = (GaussianXYNB(0.13f0), GaussianXYNBS(), GaussianXYNBSXSY(), astig)
    # Held: the background, the width, one width, z
    held = (4 => 10.0f0, 5 => 1.3f0, 6 => 1.3f0, 3 => 0.0f0)
    for (model, (k, at)) in zip(models, held), pixel in ((0.1313, 0.1258), (0.1, 0.1))
        fixed = pixel == (0.1, 0.1)
        @testset "$(nameof(typeof(model))) $pixel" begin
            camera = IdealCamera(64, 64, pixel)
            batch = generate_roi_batch(camera, model; n_rois = n, roi_size = 11, seed = 5)
            constraints = nothing
            if fixed
                c = GaussMLE.default_constraints(model, 11)
                constraints = typeof(c)(
                    Base.setindex(c.lower, at, k), Base.setindex(c.upper, at, k), c.max_step
                )
            end
            gpu, info = fit(batch; psf_model = model, backend = :gpu, constraints)
            cpu, _ = fit(batch; psf_model = model, backend = :cpu, constraints)
            @test info.backend == :gpu
            @test info.n_converged > 0.99n
            pairs = zip(gpu.emitters, cpu.emitters)
            for (value, σ) in ((:x, :σ_x), (:y, :σ_y), (:photons, :σ_photons), (:bg, :σ_bg))
                near(g, c) = abs(getfield(g, value) - getfield(c, value)) <=
                    0.1 * getfield(c, σ)
                same(g, c) = isapprox(getfield(g, σ), getfield(c, σ); rtol = 0.02)
                @test count(p -> near(p...) && same(p...), pairs) > 0.99n
            end
            name = fieldnames(typeof(first(cpu.emitters)))
            σ_held = (:σ_bg, :σ_σ, :σ_σy, :σ_z)[findfirst(==(model), models)]
            @test σ_held in name
            @test all(e -> iszero(getfield(e, σ_held)) == fixed, gpu.emitters)
        end
    end
end

# A photon where a bright spot on a background of 0 leaves the model exactly 0 expected counts
# in Float32 (test/unusable_inputs.jl checks the values on the CPU).
@testset "counts where the model expects none, on the GPU" begin
    model = GaussianXYNB(0.1f0)
    pixel_model = GaussMLE.to_pixel_units(model, 0.1f0)
    θ = GaussMLE.Params{4}(9, 9, 40000, 0)
    data = Float32[
        round(GaussMLE.evaluate_psf(pixel_model, i, j, θ)) for i in 1:17, j in 1:17, _ in 1:1
    ]
    data[9, 2, 1] = data[9, 16, 1] = 1
    for top in (0.0f0, Inf32)
        constraints = GaussMLE.ParameterConstraints{4}(
            GaussMLE.Params{4}(-1, -1, 1, 0), GaussMLE.Params{4}(19, 19, Inf, top),
            GaussMLE.Params{4}(1, 1, Inf, Inf)
        )
        on(backend) = begin
            f = GaussMLEConfig(; psf_model = model, backend, constraints)
            only(first(fit(data, f)).emitters)
        end
        gpu, cpu = on(:gpu), on(:cpu)
        @test gpu.x ≈ cpu.x atol = 0.05 * cpu.σ_x
        @test gpu.σ_x ≈ cpu.σ_x rtol = 0.02
        @test gpu.bg ≈ cpu.bg rtol = 0.02
        @test (gpu.pvalue == 0) == (cpu.pvalue == 0) == (top == 0)
    end
end
