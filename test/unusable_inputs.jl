using Test, GaussMLE, SMLMData
using GaussMLE: StaticArrays.SVector

# Inputs with nothing to fit, or something the model cannot describe: a batch without ROIs, a
# ROI with a NaN pixel, a z where an astigmatic calibration has no width. Each must stay in
# its own place: no exception, and no result a quality filter would keep.

@testset "Unusable inputs" begin
    psf = GaussianXYNB(0.13f0)
    ideal = IdealCamera(64, 64, 0.1f0)
    scmos(gain) = SCMOSCamera(
        64, 64, 0.1f0, fill(1.0f0, 64, 64); offset = 100.0f0, gain, qe = 1.0f0
    )

    astig = AstigmaticXYZNB{Float32}(0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.2, 0.4)
    spline = SplinePSFModel(
        (x, y, z) -> exp(-x^2 / (2 * (0.13 + 0.1z)^2) - y^2 / (2 * (0.13 - 0.1z)^2));
        pixel_size = 0.1, z_range = (-0.3, 0.3)
    )

    @testset "a batch without ROIs gives a result without emitters" begin
        none = Int32[]
        for camera in (ideal, scmos(0.5f0)),
                model in (psf, GaussianXYNBS(), GaussianXYNBSXSY(), astig, spline)
            for box in (0, 11)  # ROIBatch(SingleROI[], camera) has boxes of 0 pixels
                batch = ROIBatch(zeros(Float32, box, box, 0), none, none, none, camera)
                smld, info = fit(batch; psf_model = model, backend = :cpu)
                @test isempty(smld.emitters)
                @test smld.n_frames == 0
                @test info.n_fits == info.n_converged == 0
            end
        end
    end

    @testset "a NaN or infinite pixel gives p = 0 in its own ROI only" begin
        batch = generate_roi_batch(ideal, psf; n_rois = 3, seed = 1)
        clean, _ = fit(batch; backend = :cpu)
        for bad in (NaN32, Inf32, -Inf32), pixel in ((1, 1), (6, 6)),
                model in (psf, GaussianXYNBSXSY())
            data = copy(batch.data)
            data[pixel..., 2] = bad
            poisoned = ROIBatch(
                data, batch.x_corners, batch.y_corners, batch.frame_indices, ideal
            )
            smld, info = fit(poisoned; psf_model = model, backend = :cpu)
            @test info.n_converged == 2
            @test smld.emitters[2].pvalue == 0
            @test smld.emitters[2].σ_x == Inf
            model === psf || continue
            for k in (1, 3)
                @test smld.emitters[k].x == clean.emitters[k].x
                @test smld.emitters[k].pvalue == clean.emitters[k].pvalue
            end
        end
    end

    @testset "a NaN in the camera gain map gives p = 0 where a ROI covers it" begin
        corners = Int32[1 40; 1 40]
        batch = generate_roi_batch(scmos(0.5f0), psf; n_rois = 2, corners, seed = 1)
        gain = fill(0.5f0, 64, 64)
        gain[45, 45] = NaN32
        dead = ROIBatch(
            batch.data, batch.x_corners, batch.y_corners, batch.frame_indices, scmos(gain)
        )
        smld, _ = fit(dead; backend = :cpu)
        @test smld.emitters[1].pvalue > 0 && isfinite(smld.emitters[1].σ_x)
        @test smld.emitters[2].pvalue == 0 && smld.emitters[2].σ_x == Inf
    end

    @testset "a z where an astigmatic calibration has no width is rejected" begin
        # 1 + u^2 - 0.3 u^4 is negative for |u| > 2.05, reached inside the default ±1 µm
        model = AstigmaticXYZNB{Float32}(0.13, 0.13, 0, 0, -0.3, -0.3, 0.05, 0.4)
        pixel_model = GaussMLE.to_pixel_units(model, 0.1f0)
        # no value rather than an exception, and an objective no trial can win with
        beyond = SVector{5, Float32}(6, 6, 1, 1000, 10)
        mu, _ = GaussMLE.compute_pixel_derivatives(5, 8, beyond, pixel_model)
        @test isnan(mu) && isnan(GaussMLE.evaluate_psf(pixel_model, 5, 8, beyond))
        @test GaussMLE._fit_objective(12.0f0, mu, 0.0f0) == -Inf32
        # at 100 photons the noise often puts the start there, from where no step leads
        # anywhere: the start is moved toward z = 0
        n = 2000
        θ = repeat(Float32[6, 6, 0, 100, 10], 1, n)
        θ[3, :] .= range(-0.3f0, 0.3f0, n)
        batch = generate_roi_batch(
            ideal, model; true_params = θ, seed = 2, corners = ones(Int32, 2, n)
        )
        _, info = fit(batch; psf_model = model, backend = :cpu)
        @test info.n_converged > 0.98n
    end
end

@testset "positions on a Float32 camera whose edges start far from zero" begin
    # One ROI at two corners 999 pixels apart: the fitted positions must be 999 pixels apart.
    # The first pixel's width, 0.1 µm rounded at 150 µm, was used for every pixel (6 nm off).
    edges = Float32.(150.0 .+ (0:1024) .* 0.1)
    camera = IdealCamera(edges, edges)
    corners = Int32[1, 1000]
    for model in (
            GaussianXYNB(0.13f0), GaussianXYNBS(), GaussianXYNBSXSY(),
            AstigmaticXYZNB{Float32}(0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.2, 0.4),
        )
        roi = generate_roi_batch(IdealCamera(64, 64, 0.1f0), model; n_rois = 1, seed = 1)
        data = repeat(roi.data, 1, 1, 2)
        batch = ROIBatch(data, corners, corners, Int32[1, 1], camera)
        smld, _ = fit(batch; psf_model = model, backend = :cpu)
        a, b = smld.emitters
        # Float32 microns are spaced 0.015 nm at 200 µm
        @test Float64(b.x) - a.x ≈ 99.9 atol = 1.0e-4
        @test Float64(b.y) - a.y ≈ 99.9 atol = 1.0e-4
    end
end

@testset "z on a Float32 camera whose edges start far from zero" begin
    # The model's widths in pixels use the same pixel size as the positions. The first pixel
    # of this camera is 0.0998 µm wide by rounding.
    edges = Float32.(4000 .+ (0:1000) .* 0.1)
    camera = IdealCamera(edges, edges)
    spline = SplinePSFModel(
        (x, y, z) -> exp(-(x^2 + y^2) / (2 * (0.13 + 0.02z)^2)) / (0.13 + 0.02z)^2;
        pixel_size = 0.1, z_range = (-0.4, 0.4), lateral_range = 0.85
    )
    astig = AstigmaticXYZNB{Float32}(0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.2, 0.4)
    θ = GaussMLE.Params{5}(6, 6, 0.1, 5000, 5)
    for model in (astig, spline)
        pixel_model = GaussMLE.to_pixel_units(model, 0.1f0)
        mu = Float32[
            GaussMLE.evaluate_psf(pixel_model, i, j, θ) for i in 1:11, j in 1:11, _ in 1:1
        ]
        smld, _ = fit(
            ROIBatch(mu, Int32[1], Int32[1], Int32[1], camera);
            psf_model = model, backend = :cpu
        )
        @test only(smld.emitters).z ≈ 0.1 atol = 2.0e-4
    end
end
