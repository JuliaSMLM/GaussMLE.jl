using Test, GaussMLE, SMLMData

# A dead pixel of an sCMOS camera beside 400 molecules, on the GPU: each value that marks one in
# one of the camera's maps, with each kind of value in the image there. All of them give the same
# fits, with the position and the error of the fits to the images without a dead pixel.
# test/unusable_inputs.jl has these cases on the CPU, with more molecules.
@testset "a dead pixel is left out of the fits on the GPU" begin
    n = 400
    psf = GaussianXYNB(0.13f0)
    pixel = (6, 7)  # one pixel from the molecules, at (6, 6)
    marked(value, mark) = (map = fill(value, 64, 64); map[pixel...] = mark; map)
    function scmos(; maps...)
        v = merge((offset = 100.0f0, gain = 0.5f0, qe = 0.8f0, readnoise = 1.0f0), maps)
        return SCMOSCamera(64, 64, 0.1f0, v.readnoise; v.offset, v.gain, v.qe)
    end
    batch = generate_roi_batch(
        scmos(), psf; true_params = repeat(Float32[6, 6, 1000, 10], 1, n),
        corners = ones(Int32, 2, n), seed = 1
    )
    function fit_with(data, camera; backend = :gpu)
        rois = ROIBatch(data, batch.x_corners, batch.y_corners, batch.frame_indices, camera)
        smld, info = fit(rois; psf_model = psf, backend)
        @test info.backend == backend
        @test info.n_converged == n
        return smld.emitters
    end
    values(emitters, name) = [Float64(getfield(e, name)) for e in emitters]
    mean(v) = sum(v) / length(v)

    whole = fit_with(batch.data, scmos())
    first_camera = scmos(; gain = marked(0.5f0, 0.0f0))
    left_out = fit_with(batch.data, first_camera)
    on_cpu = fit_with(batch.data, first_camera; backend = :cpu)
    for name in (:x, :y)
        v, σ = values(left_out, name), mean(values(left_out, Symbol(:σ_, name)))
        σ_whole = mean(values(whole, Symbol(:σ_, name)))
        @test abs(mean(v) - 0.55) < 4σ / sqrt(n)
        @test sqrt(mean(abs2.(v .- mean(v)))) / σ ≈ 1 atol = 0.15
        @test 1 < σ / σ_whole < 1.1  # one pixel of 121 less
        # the same molecules: only the information of that pixel is between the two fits
        @test abs(mean(v .- values(whole, name))) < 4 * sqrt(σ^2 - σ_whole^2) / sqrt(n) + 0.01σ
        @test maximum(abs.(v .- values(on_cpu, name))) < 0.1σ
    end

    for (name, value, mark) in (
                (:gain, 0.5f0, 0.0f0), (:gain, 0.5f0, NaN32), (:gain, 0.5f0, Inf32),
                (:qe, 0.8f0, 0.0f0), (:qe, 0.8f0, NaN32), (:qe, 0.8f0, Inf32),
                (:offset, 100.0f0, NaN32), (:offset, 100.0f0, Inf32),
                (:readnoise, 1.0f0, NaN32), (:readnoise, 1.0f0, Inf32),
            ), raw in (nothing, 0.0f0, 65535.0f0, NaN32, Inf32)
        @testset "$name $mark, $(raw === nothing ? "counts" : raw) in the image" begin
            data = copy(batch.data)
            raw === nothing || (data[pixel..., :] .= raw)
            emitters = fit_with(data, scmos(; (name => marked(value, mark),)...))
            for field in (:x, :y, :photons, :bg, :σ_x, :σ_y, :σ_photons, :σ_bg, :pvalue)
                @test values(emitters, field) == values(left_out, field)
            end
        end
    end
end
