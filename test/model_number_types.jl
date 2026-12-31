using Test, GaussMLE, SMLMData

# A model given in another number type than Float32, the one fits run in, is the same model:
# GaussianXYNB(0.13) stopped inside the fit with a MethodError.

struct OwnModel{T} <: GaussMLE.PSFModel{4, T} end

@testset "a model takes any real numbers" begin
    square = IdealCamera(64, 64, 0.1f0)
    uneven = IdealCamera(64, 64, (0.1, 0.12))  # pixels that are not square
    scmos = SCMOSCamera(
        64, 64, 0.1f0, fill(1.0f0, 64, 64); offset = 100.0f0, gain = 0.5f0, qe = 1.0f0
    )
    values = (0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.2, 0.4)
    astig = AstigmaticXYZNB{Float32}(values...)
    exact = map(v -> rationalize(v), values)
    same_model = (
        GaussianXYNB(0.13f0) => (
            GaussianXYNB(0.13), GaussianXYNB(13 // 100), GaussianXYNB(big"0.13"),
        ),
        GaussianXYNBS() => (GaussianXYNBS{Float64}(),),
        GaussianXYNBSXSY() => (GaussianXYNBSXSY{Float64}(),),
        astig => (
            AstigmaticXYZNB{Float64}(values...), AstigmaticXYZNB(values...),
            AstigmaticXYZNB(Float32.(values)...), AstigmaticXYZNB(exact...),
            AstigmaticXYZNB(0.13f0, values[2:end]...),
        ),
    )
    fields = (:x, :y, :photons, :σ_x, :pvalue)
    @testset "$(nameof(typeof(model)))" for (model, others) in same_model
        for camera in (square, uneven, scmos)
            batch = generate_roi_batch(camera, model; n_rois = 20, seed = 1)
            expected = fit(batch; psf_model = model, backend = :cpu)[1].emitters
            @test all(e -> isfinite(e.σ_x), expected)
            for other in others
                @test GaussMLEConfig(; psf_model = other).psf_model === model
                fitted = fit(batch; psf_model = other, backend = :cpu)[1].emitters
                for field in fields
                    @test getfield.(fitted, field) == getfield.(expected, field)
                end
                @test size(generate_roi_batch(camera, other; n_rois = 2).data, 3) == 2
            end
        end
        images = Float64.(generate_roi_batch(square, model; n_rois = 5, seed = 2).data)
        on(psf_model) = fit(images, GaussMLEConfig(; psf_model, backend = :cpu))[1].emitters
        for other in others
            @test getfield.(on(other), :x) == getfield.(on(model), :x)
        end
    end

    # A width in whole numbers of microns is not whole in pixels
    for camera in (IdealCamera(64, 64, 0.15), IdealCamera(64, 64, (0.15, 0.17)))
        batch = generate_roi_batch(camera, GaussianXYNB(1); n_rois = 5, roi_size = 41, seed = 1)
        fitted = fit(batch; psf_model = GaussianXYNB(1), backend = :cpu)[1].emitters
        expected = fit(batch; psf_model = GaussianXYNB(1.0f0), backend = :cpu)[1].emitters
        @test getfield.(fitted, :x) == getfield.(expected, :x)
        @test all(e -> isfinite(e.σ_x), fitted)
    end

    # A caller's own model says which type it needs
    @test GaussMLEConfig(; psf_model = OwnModel{Float32}()).psf_model === OwnModel{Float32}()
    @test_throws "make it a PSFModel{4, Float32}" GaussMLEConfig(;
        psf_model = OwnModel{Float64}()
    )
end
