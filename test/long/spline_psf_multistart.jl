# SplinePSFModel fits from several z starts. One Levenberg-Marquardt start can sit in the
# wrong basin of a defocused ROI; the default (the scan start plus fixed z starts, one per
# 0.4 µm over the central 80 % of z_range) recovers it. Scene: a vector PSF with mismatched
# media (n_medium 1.335, coverslip and immersion 1.516) and Noll 5/6/7/11 aberrations of
# 0.25/-0.15/0.12/0.08 rad, the stage moved 0.85 µm toward the objective so that the focus
# lies about 0.6 µm above the coverslip, a 15 px box of 0.1 µm pixels, 3000 photons,
# background 10, z_range (0, 1.2), and 200 ROIs in each band 0.4 to 0.5 µm from focus. Every
# depth is above the coverslip (z >= 0): below it, a vector PSF whose NA exceeds the sample's
# index holds more light than was emitted. On 1,000 ROIs per band, starts = 1 ended more than
# 0.05 below the reference in none of the fits on the coverslip's side of focus and in 77 to
# 96 on the other side; the default in none. The reference is the better of the LM fit from
# the true parameters at 200 iterations and the fits themselves.
using Test, GaussMLE, MicroscopePSFs, SMLMData, StaticArrays, Random
using SMLMSim: poisson_noise

@testset "SplinePSFModel: several z starts reach the likelihood maximum" begin
    zc = ZernikeCoefficients(15)
    zc.phase[5] = 0.25
    zc.phase[6] = -0.15
    zc.phase[7] = 0.12
    zc.phase[11] = 0.08
    vpsf = VectorPSF(
        1.4, 0.68; base_zernike = zc, n_medium = 1.335, n_coverslip = 1.516,
        n_immersion = 1.516, z_stage = 0.85
    )
    spline = SplinePSF(vpsf, -1.2:0.1:1.2, -1.2:0.1:1.2, 0.0:0.1:1.3)
    px, box, n = 0.1, 15, 400
    photons, bg = 3000.0, 10.0
    z_range = (0.0, 1.2)
    model_one = SplinePSFModel(spline; pixel_size = px, z_range, starts = 1)
    model_default = SplinePSFModel(spline; pixel_size = px, z_range)
    @test model_default.starts == 5

    edges = collect(0:box) .* px
    rng = Xoshiro(3)
    Random.seed!(3)  # SMLMSim's noise draws from the global generator
    truth = [
        (
            8 + rand(rng) - 0.5, 8 + rand(rng) - 0.5,
            (k <= n ÷ 2 ? 0.1 : 1.0) + 0.1rand(rng),
        ) for k in 1:n
    ]
    signal = zeros(Float32, box, box, n)
    for (k, (x, y, z)) in enumerate(truth)
        emitters = [Emitter3D((x - 0.5) * px, (y - 0.5) * px, z, photons)]
        signal[:, :, k] .= MicroscopePSFs.integrate_pixels(
            spline, edges, edges, emitters; sampling = 8
        ) .+ bg
    end
    data = Float32.(poisson_noise(signal))
    batch = ROIBatch(
        data, ones(Int32, n), ones(Int32, n), Int32.(1:n), IdealCamera(64, 64, px)
    )

    # Poisson log-likelihood of one ROI under θ (pixels), summed in Float64
    ll(roi, θ) = sum(
        roi[i, j] * log(Float64(GaussMLE.evaluate_psf(model_one, i, j, θ))) -
            Float64(GaussMLE.evaluate_psf(model_one, i, j, θ)) for j in 1:box, i in 1:box
    )
    cons = GaussMLE.default_constraints(model_one, box)
    vmap = zeros(Float32, box, box)
    lm(roi, θ0, it) = first(
        GaussMLE._lm_fit(
            roi, box, model_one, Val(false), vmap, Int32(1), Int32(1), cons, it, θ0
        )
    )

    fitted = map((model_one, model_default)) do model
        smld, _ = fit(batch; psf_model = model, backend = :cpu)
        e = smld.emitters
        # ROI corner (1, 1): pixel x sits at e.x / px + 0.5, as in spline_psf_defocus.jl
        [
            ll(
                view(data, :, :, k),
                SVector{5, Float32}(
                    e[k].x / px + 0.5, e[k].y / px + 0.5, e[k].z, e[k].photons, e[k].bg
                )
            ) for k in 1:n
        ]
    end
    reference = map(1:n) do k
        x, y, z = truth[k]
        best = ll(
            view(data, :, :, k),
            lm(view(data, :, :, k), SVector{5, Float32}(x, y, z, photons, bg), 200)
        )
        max(best, fitted[1][k], fitted[2][k])
    end

    for (name, s, min_short) in (
            ("z 0.1..0.2 µm", 1:(n ÷ 2), 0),
            ("z 1.0..1.1 µm", (n ÷ 2 + 1):n, 5),
        )
        @testset "$name" begin
            short_one = count(>(0.05), reference[s] .- fitted[1][s])
            short_default = count(>(0.05), reference[s] .- fitted[2][s])
            @info "$name: short $short_one (starts = 1), $short_default (default)"
            @test short_default == 0
            @test short_one >= min_short
        end
    end
end
