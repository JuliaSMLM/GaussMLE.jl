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

    @testset "a batch without ROIs gives a result without emitters" begin
        none = Int32[]
        for camera in (ideal, scmos(0.5f0)), model in (psf, GaussianXYNBS())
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
        for bad in (NaN32, Inf32), pixel in ((1, 1), (6, 6)),
                model in (psf, GaussianXYNBSXSY())
            data = copy(batch.data)
            data[pixel..., 2] = bad
            poisoned = ROIBatch(
                data, batch.x_corners, batch.y_corners, batch.frame_indices, ideal
            )
            smld, _ = fit(poisoned; psf_model = model, backend = :cpu)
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

    @testset "a z where the astigmatic width polynomial is negative has no likelihood" begin
        # 1 + u^2 - 0.3 u^4 is negative for |u| > 2.05, reached inside the default ±1 µm
        model = GaussMLE.to_pixel_units(
            AstigmaticXYZNB{Float32}(0.13, 0.13, 0, 0, -0.3, -0.3, 0.2, 0.4), 0.1f0
        )
        θ(z) = SVector{5, Float32}(6, 6, z, 1000, 10)
        # inside, the guard changes nothing: the widths of the documented formula
        z = 0.3f0
        width(u) = 1.3 * sqrt(1 + u^2 - 0.3 * u^4)
        reference = GaussMLE.evaluate_psf(
            GaussianXYNBSXSY(), 5, 8, SVector{6, Float32}(
                6, 6, 1000, 10, width((z - 0.2) / 0.4), width((z + 0.2) / 0.4)
            )
        )
        @test first(GaussMLE.compute_pixel_derivatives(5, 8, θ(z), model)) ≈ reference
        @test GaussMLE.evaluate_psf(model, 5, 8, θ(z)) ≈ reference
        # outside, NaN rather than an exception, and an objective that no trial can win with
        mu, _ = GaussMLE.compute_pixel_derivatives(5, 8, θ(1.0f0), model)
        @test isnan(mu)
        @test isnan(GaussMLE.evaluate_psf(model, 5, 8, θ(1.0f0)))
        @test GaussMLE._fit_objective(12.0f0, mu, 0.0f0) == -Inf32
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
