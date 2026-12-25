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

    @testset "a pixel without a gain gives p = 0 where a ROI covers it" begin
        # A gain of 0 gave 0 electrons whatever the pixel recorded, as if it were a dark pixel:
        # beside a spot it moved the position by twice its uncertainty, with p near 1.
        corners = Int32[1 40; 1 40]
        batch = generate_roi_batch(scmos(0.5f0), psf; n_rois = 2, corners, seed = 1)
        for bad in (NaN32, 0.0f0, -0.5f0)
            gain = fill(0.5f0, 64, 64)
            gain[45, 46] = bad
            dead = ROIBatch(
                batch.data, batch.x_corners, batch.y_corners, batch.frame_indices, scmos(gain)
            )
            smld, _ = @test_logs (:warn, r"1 of 2 ROIs cover a pixel") fit(dead; backend = :cpu)
            @test smld.emitters[1].pvalue > 0 && isfinite(smld.emitters[1].σ_x)
            @test smld.emitters[2].pvalue == 0 && smld.emitters[2].σ_x == Inf
        end
        zero_gain = ROIBatch(
            batch.data, batch.x_corners, batch.y_corners, batch.frame_indices, scmos(0.0f0)
        )
        @test_throws "gain must be finite and positive" fit(zero_gain; backend = :cpu)
    end

    @testset "a dead pixel with a large read noise has no weight" begin
        # What the warning advises. The pixel, one from the center of a spot, records nothing.
        n = 2000
        truth = repeat(Float32[6, 6, 1000, 10], 1, n)
        corners = ones(Int32, 2, n)
        batch = generate_roi_batch(
            scmos(0.5f0), psf; true_params = truth, corners, seed = 4
        )
        data = copy(batch.data)
        data[6, 7, :] .= 0.0f0
        gain, readnoise = fill(0.5f0, 64, 64), fill(1.0f0, 64, 64)
        gain[6, 7], readnoise[6, 7] = 1.0f0, 1.0f4
        camera = SCMOSCamera(64, 64, 0.1f0, readnoise; offset = 100.0f0, gain, qe = 1.0f0)
        dead = ROIBatch(data, batch.x_corners, batch.y_corners, batch.frame_indices, camera)
        smld, info = fit(dead; backend = :cpu)
        x = [Float64(e.x) for e in smld.emitters]
        σ = sqrt(sum(e -> Float64(e.σ_x)^2, smld.emitters) / n)
        mean_x = sum(x) / n
        @test info.n_converged == n
        @test abs(mean_x - 0.55) < 4σ / sqrt(n)
        @test sqrt(sum(abs2, x .- mean_x) / (n - 1)) / σ ≈ 1 atol = 0.07
    end

    @testset "negative counts of an IdealCamera give a warning" begin
        # Counts with a background of 5 subtracted keep its noise. Taken as Poisson they gave
        # uncertainties 0.7 of the scatter, without a word; with the subtracted background as
        # the variance map the likelihood is that of the counts before the subtraction.
        n = 4000
        truth = repeat(Float32[6, 6, 300, 6], 1, n)
        batch = generate_roi_batch(
            ideal, psf; true_params = truth, corners = ones(Int32, 2, n), seed = 6
        )
        data = batch.data .- 5.0f0
        cut = ROIBatch(data, batch.x_corners, batch.y_corners, batch.frame_indices, ideal)
        cpu = GaussMLEConfig(; psf_model = psf, backend = :cpu)
        ratio(smld) = begin
            x = [Float64(e.x) for e in smld.emitters]
            σ = sqrt(sum(e -> Float64(e.σ_x)^2, smld.emitters) / n)
            sqrt(sum(abs2, x .- sum(x) / n) / (n - 1)) / σ
        end
        array, _ = @test_logs (:warn, r"negative counts") fit(data, cpu)
        @test_logs (:warn, r"negative counts") fit(cut, cpu)
        @test ratio(array) > 1.3
        noise, _ = @test_logs fit(data, cpu; variance_map = fill(5.0f0, 11, 11))
        before, _ = @test_logs fit(batch, cpu)
        @test ratio(noise) ≈ 1 atol = 0.05
        for (a, b) in zip(noise.emitters[1:200], before.emitters[1:200])
            @test a.x ≈ b.x atol = 0.05 * b.σ_x
            @test a.bg + 5 ≈ b.bg atol = 0.05 * b.σ_bg
            @test a.pvalue ≈ b.pvalue atol = 0.02
        end
    end

    @testset "a count where the model expects none counts against the fit" begin
        # In Float32 a Gaussian pixel integral is 0 seven widths from the center. With a
        # background of 0 the model then expects no counts there, and a photon in such a pixel
        # was left out of the fit and of the p-value, which came back as 1.
        model = GaussianXYNB(0.1f0)
        pixel_model = GaussMLE.to_pixel_units(model, 0.1f0)
        θ = GaussMLE.Params{4}(9, 9, 40000, 0)
        mu = Float32[GaussMLE.evaluate_psf(pixel_model, i, j, θ) for i in 1:17, j in 1:17]
        @test mu[9, 2] == mu[9, 16] == 0
        data = round.(mu)
        data[9, 2] = data[9, 16] = 1
        limits(top) = GaussMLE.ParameterConstraints{4}(
            GaussMLE.Params{4}(-1, -1, 1, 0), GaussMLE.Params{4}(19, 19, Inf, top),
            GaussMLE.Params{4}(1, 1, Inf, Inf)
        )
        held, _ = fit(
            data, GaussMLEConfig(; psf_model = model, backend = :cpu, constraints = limits(0))
        )
        @test held.pvalue == 0
        @test held.σ_x ≈ 0.1 / sqrt(40000) rtol = 0.1
        # a free background rises from 0 to explain the two photons
        free, info = fit(
            data, GaussMLEConfig(; psf_model = model, backend = :cpu, constraints = limits(Inf))
        )
        @test info.n_converged == 1
        # where the likelihood of these counts is highest, here by bisection in Float64
        slope(b) = sum(d / (m + b) - 1 for (d, m) in zip(Float64.(data), Float64.(mu)))
        lo, hi = 1.0e-6, 1.0
        for _ in 1:60
            b = (lo + hi) / 2
            slope(b) > 0 ? (lo = b) : (hi = b)
        end
        @test free.bg ≈ lo rtol = 0.02
        @test free.pvalue > 0.5
        @test isfinite(GaussMLE._fit_objective(1.0f0, 0.0f0, 0.0f0))
        @test isfinite(GaussMLE._fit_objective(1000.0f0, 1.0f-5, 0.0f0))
        @test GaussMLE._fit_objective(1.0f0, -1.0f-3, 0.0f0) == -Inf32
    end

    @testset "a camera whose pixels are not evenly spaced is refused" begin
        widths = fill(0.1, 64)
        widths[35] = 0.15
        uneven = IdealCamera(cumsum([0.0; widths]), collect(0:64) .* 0.1)
        batch = generate_roi_batch(ideal, psf; n_rois = 2, corners = Int32[1 41; 1 1], seed = 1)
        on_uneven = ROIBatch(
            batch.data, batch.x_corners, batch.y_corners, batch.frame_indices, uneven
        )
        for model in (psf, GaussianXYNBS(), GaussianXYNBSXSY(), astig, spline)
            @test_throws "unevenly spaced x pixel edges" fit(
                on_uneven; psf_model = model, backend = :cpu
            )
        end
        @test_throws "unevenly spaced x pixel edges" generate_roi_batch(uneven, psf)
    end

    @testset "z bounds that only touch the range of a spline are refused" begin
        batch = generate_roi_batch(ideal, psf; n_rois = 1, seed = 1)
        bounds(lo, hi) = begin
            c = GaussMLE.default_constraints(spline, 11)
            typeof(c)(Base.setindex(c.lower, lo, 3), Base.setindex(c.upper, hi, 3), c.max_step)
        end
        top, bottom = spline.z_range[2], spline.z_range[1]
        fit_z(lo, hi) = fit(
            batch; psf_model = spline, backend = :cpu, constraints = bounds(lo, hi)
        )
        @test_throws "only at z" fit_z(top, 0.8f0)
        @test_throws "only at z" fit_z(-0.8f0, bottom)
        @test_throws "do not intersect" fit_z(0.4f0, 0.8f0)
        held, _ = fit_z(top, top)
        @test only(held.emitters).z == top && only(held.emitters).σ_z == 0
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
