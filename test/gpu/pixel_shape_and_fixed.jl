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
