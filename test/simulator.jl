using Test, GaussMLE, SMLMData, Statistics

@testset "generate_roi_batch" begin
    camera = IdealCamera(128, 128, 0.1f0)
    psf = GaussianXYNB(0.13f0)
    astig = AstigmaticXYZNB{Float32}(0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.2, 0.4)

    @testset "every ROI lies on the sensor in every corner mode" begin
        # 25 ROIs do not divide into 2 clusters, and a 128-pixel sensor holds 36 places 20
        # pixels apart: the remaining corners were never set
        for mode in (:clustered, :grid, :random), n in (1, 9, 25, 36, 37, 109)
            batch = generate_roi_batch(
                camera, psf; n_rois = n, corner_mode = mode, seed = 3
            )
            @test all(c -> 1 <= c <= 118, batch.x_corners)
            @test all(c -> 1 <= c <= 118, batch.y_corners)
        end
        places(n) = begin
            b = generate_roi_batch(camera, psf; n_rois = n, corner_mode = :grid)
            collect(zip(b.x_corners, b.y_corners))
        end
        @test allunique(places(36))
        @test places(40) == [places(36); places(36)[1:4]]
        # a sensor too small for a cluster center one ROI from its edges
        small = generate_roi_batch(
            IdealCamera(24, 24, 0.1f0), psf; n_rois = 10, corner_mode = :clustered
        )
        @test all(c -> 1 <= c <= 14, small.x_corners)
        for mode in (:clustered, :grid, :random)
            @test isempty(generate_roi_batch(camera, psf; n_rois = 0, corner_mode = mode))
            @test_throws ArgumentError generate_roi_batch(
                IdealCamera(9, 12, 0.1f0), psf; n_rois = 3, corner_mode = mode
            )
            one_place = generate_roi_batch(
                IdealCamera(11, 11, 0.1f0), psf; n_rois = 2, corner_mode = mode,
                min_spacing = 0
            )
            @test one_place.x_corners == one_place.y_corners == [1, 1]
        end
    end

    @testset "default emitters are centered in the ROI, whatever its size" begin
        for box in (5, 7, 11, 15)
            batch = generate_roi_batch(
                camera, psf; n_rois = 400, roi_size = box, xy_variation = 0.0f0, seed = 1
            )
            total = dropdims(sum(batch.data; dims = 3); dims = 3) .- 400 * 10
            center = (box + 1) / 2
            # 4e5 photons of a 1.3 pixel PSF: the centroid is good to 0.01 pixel
            @test sum(total .* (1:box)') / sum(total) ≈ center atol = 0.05
            @test sum(total .* (1:box)) / sum(total) ≈ center atol = 0.05
        end
    end

    @testset "true_params of any real element type" begin
        for (model, θ) in (
                (psf, [6, 6, 1000, 10]), (GaussianXYNBS(), [6, 6, 1000, 10, 1.3]),
                (astig, [6, 6, 0.1, 1000, 10]),
            )
            batches = map((Float32, Float64)) do T
                generate_roi_batch(camera, model; true_params = repeat(T.(θ), 1, 4), seed = 2)
            end
            @test batches[1].data == batches[2].data
        end
        # Float64 models, with default and with given parameters
        for model in (GaussianXYNB(0.13), AstigmaticXYZNB{Float64}(0.13, 0.13, 0, 0, 0, 0, 0.2, 0.4))
            @test all(isfinite, generate_roi_batch(camera, model; n_rois = 2).data)
        end
        @test size(generate_roi_batch(camera, psf; true_params = [6; 6; 1000; 10;;]).data) ==
            (11, 11, 1)
    end

    @testset "parameters without an image are refused" begin
        # They gave pixels of 0 counts, which look like a dark image
        scmos = SCMOSCamera(128, 128, 0.1f0, 1.0f0)
        for cam in (camera, scmos), (photons, bg) in ((NaN, 10), (Inf, 10), (1000, -5), (-1000, 1))
            @test_throws "expected count" generate_roi_batch(
                cam, psf; true_params = [6; 6; photons; bg;;]
            )
        end
        # refused where a pixel without quantum efficiency would hide it
        qe = ones(Float32, 128, 128)
        qe[6, 6] = 0
        blind = SCMOSCamera(128, 128, 0.1f0, fill(1.0f0, 128, 128); qe)
        @test_throws "expected count" generate_roi_batch(
            blind, psf; true_params = [6; 6; -100; 8;;], corners = Int32[1; 1;;]
        )
        # a pixel marked dead in the map detects nothing: only offset and read noise are left
        for mark in (0.0f0, NaN32)
            qe[6, 6] = mark
            marked = SCMOSCamera(128, 128, 0.1f0, fill(1.0f-3, 128, 128); offset = 100.0f0, qe)
            roi = generate_roi_batch(
                marked, psf; true_params = [6; 6; 1000; 10;;], corners = Int32[1; 1;;]
            ).data
            @test roi[6, 6, 1] ≈ 100 atol = 0.1
            @test roi[6, 7, 1] > 120
        end
        dark = generate_roi_batch(camera, psf; true_params = [6; 6; 0; 0;;])
        @test all(iszero, dark.data)
        # 100 ROIs asked for, parameters for one: one came back
        @test_throws "one per ROI" generate_roi_batch(
            camera, psf; n_rois = 100, true_params = [6; 6; 1000; 10;;]
        )
        @test length(generate_roi_batch(camera, psf)) == 100
    end
end
