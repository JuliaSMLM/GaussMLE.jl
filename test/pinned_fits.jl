# Fits that did not localize an emitter, or measure its width, report infinite uncertainties:
# a fit pinned on a position or width bound (applied on the host after the kernel) and a
# Fisher matrix singular to working precision (decided in the kernel by `_invert_fisher`). The ROIs below are
# rendered noise-free by SMLMSim: a Gaussian PSF on a 9 x 9 sCMOS camera (0.1 um pixels,
# gain 1, offset 0, read noise 1 e-) with the emitter beyond the box edge, fitted with
# GaussianXYNBS. The first (x 5, y 12 px, 10,000 photons, PSF sigma 0.13 um, background 10
# per pixel) lies 1 px beyond the upper y bound (11 px), so the likelihood rises up to the
# bound, and its Fisher matrix there can be inverted: only the bound makes it report Inf.
# Each of these fits meets its convergence test (`n_converged`, or the kernel's flag), so it
# is the path itself that reports Inf.
using Test, GaussMLE, SMLMData, StaticArrays, Random
using MicroscopePSFs: GaussianPSF, SplinePSF
using SMLMSim: gen_images, poisson_noise

const SIM_CAMERA = SCMOSCamera(9, 9, 0.1f0, 1.0f0)

# Noise-free 9 x 9 ROI on SIM_CAMERA of one emitter at pixel position (x, y), pixel centers
# at 1..9.
function sim_roi(x, y, photons, bg, psf_sigma)
    um(p) = (p - 0.5f0) * 0.1f0
    e = Emitter2DFit{Float32}(
        um(x), um(y), Float32(photons), 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0
    )
    images, _ = gen_images(BasicSMLD([e], SIM_CAMERA, 1, 1), GaussianPSF(psf_sigma); bg)
    return reshape(Float32.(images[:, :, 1]), 9, 9, 1)
end

@testset "Fits on a bound and singular Fisher matrices" begin
    zp_batch = ROIBatch(
        sim_roi(5.0f0, 12.0f0, 10000, 10.0, 0.13), Int32[1], Int32[1], Int32[1], SIM_CAMERA
    )
    emitter_sigmas(e) = (e.σ_x, e.σ_y, e.σ_photons, e.σ_bg, e.σ_σ)

    @testset "a fit pinned on its y bound reports Inf" begin
        smld, info = fit(zp_batch; psf_model = GaussianXYNBS(), backend = :cpu)
        e = only(smld.emitters)
        @test e.y ≈ (11 - 0.5) * 0.1 atol = 1.0e-6  # the upper bound, 11 px, in microns
        @test all(==(Inf32), emitter_sigmas(e))
        @test e.σ_xy == 0
        @test isfinite(e.x) && isfinite(e.y) && isfinite(e.photons) && isfinite(e.pvalue)
        @test info.n_converged == 1
    end

    @testset "a fitted width on its limit reports Inf" begin
        # Spots of 20,000 photons on a background of 5, 21 x 21 pixels, noise-free, whose
        # widths in x and y are inside the limits of 0.3 and 5 pixels or beyond one of them.
        # With finite uncertainties a true width of 0.6 um came back as 0.500 +- 0.010 um.
        camera = IdealCamera(64, 64, 0.1f0)
        function width_fit(σx, σy, model; constraints = nothing)
            psf = GaussMLE.to_pixel_units(GaussianXYNBSXSY(), 0.1f0)
            theta = GaussMLE.Params{6}(11, 11, 20000, 5, σx / 0.1, σy / 0.1)
            mu = Float32[GaussMLE.evaluate_psf(psf, i, j, theta) for i in 1:21, j in 1:21]
            batch = ROIBatch(
                reshape(mu, 21, 21, 1), Int32[1], Int32[1], Int32[1], camera
            )
            smld, info = fit(batch; psf_model = model, backend = :cpu, constraints)
            @test info.n_converged == 1
            return only(smld.emitters)
        end
        xy_sigmas(e) = (e.σ_x, e.σ_y, e.σ_photons, e.σ_bg, e.σ_σx, e.σ_σy)

        for (width, limit) in ((0.6, 0.5), (0.02, 0.03))
            e = width_fit(width, width, GaussianXYNBS())
            @test e.σ ≈ limit atol = 1.0e-6
            @test all(==(Inf32), emitter_sigmas(e)) && e.σ_xy == 0
            @test isfinite(e.x) && isfinite(e.photons) && isfinite(e.pvalue)
        end
        # One of two widths is enough, whichever it is
        for (σx, σy) in ((0.6, 0.13), (0.13, 0.6))
            e = width_fit(σx, σy, GaussianXYNBSXSY())
            @test max(e.σx, e.σy) ≈ 0.5 atol = 1.0e-6
            @test all(==(Inf32), xy_sigmas(e)) && e.σ_xy == 0
        end
        # Inside the limits nothing changes
        @test all(isfinite, emitter_sigmas(width_fit(0.45, 0.45, GaussianXYNBS())))
        @test all(isfinite, xy_sigmas(width_fit(0.45, 0.13, GaussianXYNBSXSY())))
        # A wider limit from the caller measures the wide spot; a width held fixed is no hit
        limits(lo, hi) = GaussMLE.ParameterConstraints{5}(
            GaussMLE.Params{5}(-1, -1, 1, 0.01, lo),
            GaussMLE.Params{5}(23, 23, Inf32, Inf32, hi),
            GaussMLE.Params{5}(1, 1, Inf32, Inf32, 0.5),
        )
        wide = width_fit(0.6, 0.6, GaussianXYNBS(); constraints = limits(0.3, 10))
        @test wide.σ ≈ 0.6 atol = 1.0e-3
        @test all(isfinite, emitter_sigmas(wide))
        held = width_fit(0.45, 0.45, GaussianXYNBS(); constraints = limits(4.5, 4.5))
        @test isfinite(held.σ_x) && isfinite(held.σ_y)
    end

    @testset "a ROI with a Fisher matrix singular to accumulation error" begin
        # The emitter is just beyond the first row (x 8.8, y -0.9 px, PSF sigma 0.05 um,
        # 57163 photons, background 9.8). No position ends on a bound, but the Fisher matrix
        # is singular to working precision. At the fit's end point its smallest Jacobi-scaled
        # Cholesky pivot is about 20 to 23 eps on the CPU paths of KernelAbstractions 0.9 and
        # 0.10: above N * eps, where that tolerance reports sigma_x = 40 nm (finite, and
        # plausible) and sigma_y = 1.2 um, and at or below n_pixels * eps, the accumulation
        # error of the Float32 sum over the box's pixels. The pivot is rounding noise and
        # moves with the platform; the constructed matrix in the `_invert_fisher` test below
        # holds that band on every path.
        roi = sim_roi(8.8f0, -0.9f0, 57163, 9.8, 0.05)
        batch = ROIBatch(roi, Int32[1], Int32[1], Int32[1], SIM_CAMERA)
        smld, info = fit(batch; psf_model = GaussianXYNBS(), backend = :cpu)
        e = only(smld.emitters)
        lo, hi = (-1 - 0.5) * 0.1, (11 - 0.5) * 0.1  # the x and y bounds in microns
        @test lo + 1.0e-3 < e.x < hi - 1.0e-3 && lo + 1.0e-3 < e.y < hi - 1.0e-3
        @test all(==(Inf32), emitter_sigmas(e))
        @test isfinite(e.x) && isfinite(e.y) && isfinite(e.photons)
        @test info.n_converged == 1
    end

    @testset "parameters the caller holds fixed are not pinned" begin
        box = 9
        psf = GaussMLE.to_pixel_units(GaussianXYNB(0.13f0), 0.1f0)
        theta = GaussMLE.Params{4}(5.0f0, 5.0f0, 2000.0f0, 10.0f0)
        mu = Float32[GaussMLE.evaluate_psf(psf, i, j, theta) for i in 1:box, j in 1:box]
        Random.seed!(3)
        data = reshape(Float32.(poisson_noise(mu)), box, box, 1)
        batch = ROIBatch(data, Int32[1], Int32[1], Int32[1], IdealCamera(32, 32, 0.1f0))
        # x and y held at the truth: lower == upper, inside the box
        constraints = GaussMLE.ParameterConstraints{4}(
            GaussMLE.Params{4}(5.0f0, 5.0f0, 1.0f0, 0.01f0),
            GaussMLE.Params{4}(5.0f0, 5.0f0, Inf32, Inf32),
            GaussMLE.Params{4}(1.0f0, 1.0f0, 100.0f0, 2.0f0),
        )
        smld, _ = fit(batch; backend = :cpu, iterations = 50, constraints)
        e = only(smld.emitters)
        @test isfinite(e.x) && isfinite(e.y)
        @test isfinite(e.σ_photons) && isfinite(e.σ_bg)
    end

    @testset "the kernel itself reports Inf, never a zero, for a singular matrix" begin
        # Bypasses the host step. The emitter is beyond the corner past the last row and
        # column (x 11.0, y 10.5 px, PSF sigma 0.07 um, 44955 photons, background 2.1); the
        # fit stops inside its bounds (just outside the box) with a Fisher matrix singular in
        # Float32 (at its end point the Jacobi-scaled Cholesky meets a negative pivot on the
        # CPU paths of KernelAbstractions 0.9 and 0.10), and the kernel alone must not turn
        # the failed inversion into a number.
        psf = GaussMLE._model_for_camera(GaussianXYNBS(), SIM_CAMERA)
        variance_map = GaussMLE.extract_variance_map(SIM_CAMERA, Float32)
        data = Float32.(
            GaussMLE.to_electrons(
                sim_roi(11.0f0, 10.5f0, 44955, 2.1, 0.07), SIM_CAMERA, Int32[1], Int32[1]
            )
        )
        constraints = GaussMLE._resolve_constraints(nothing, psf, 9)
        ka = GaussMLE.KernelAbstractions
        kernel = GaussMLE.unified_gaussian_mle_kernel!(ka.CPU(), 64)
        results = zeros(Float32, 5, 1)
        uncertainties = zeros(Float32, 5, 1)
        covariances = zeros(Float32, 3, 1)
        chi2 = zeros(Float32, 1)
        converged = zeros(UInt8, 1)
        kernel(
            results, uncertainties, covariances, chi2, converged, data, psf, Val(true),
            variance_map, Int32[1], Int32[1], constraints, GaussMLE._default_iterations(psf);
            ndrange = 1
        )
        ka.synchronize(ka.CPU())
        @test all(k -> constraints.lower[k] < results[k, 1] < constraints.upper[k], 1:2)
        @test all(==(Inf32), uncertainties)
        @test all(iszero, covariances)
        @test converged == [0x01]
    end

    @testset "_invert_fisher fails singular matrices and inverts a good one" begin
        singular = SMatrix{3, 3, Float32}(1, 0, 1, 0, 1, 1, 1, 1, 2)  # row 3 = row 1 + row 2
        ok, _ = GaussMLE._invert_fisher(singular, 81)
        @test !ok
        # Singular to Float32 precision (condition about 1.7e7): the plain Cholesky passes
        # with pivot 2^-22, below 81 * eps(Float32), the tolerance of a 9 x 9 box, and its
        # inverse would be rounding.
        a = 1.0f0 - eps(Float32)
        near = SMatrix{3, 3, Float32}(1, a, 0, a, 1, 0, 0, 0, 1)
        @test first(GaussMLE.static_cholesky_decomposition(near))
        ok, _ = GaussMLE._invert_fisher(near, 81)
        @test !ok
        # Pivot 1 - b^2 of about 20 eps: above N * eps (N = 3 parameters), so a tolerance of
        # N * eps passes it, and at or below 81 * eps, the accumulation error of a 9 x 9 box.
        b = sqrt(1.0f0 - 20 * eps(Float32))
        band = SMatrix{3, 3, Float32}(1, b, 0, b, 1, 0, 0, 0, 1)
        @test 3 * eps(Float32) < 1 - b^2 <= 81 * eps(Float32)
        @test first(GaussMLE.static_cholesky_decomposition(band, 3 * eps(Float32)))
        ok, _ = GaussMLE._invert_fisher(band, 81)
        @test !ok
        good = SMatrix{3, 3, Float32}(4, 1, 0, 1, 3, 1, 0, 1, 2)
        ok, inverse = GaussMLE._invert_fisher(good, 81)
        @test ok
        @test Matrix{Float64}(inverse) ≈ inv(Matrix{Float64}(good)) rtol = 1.0e-5
    end

    @testset "an IdealCamera emitter 2 px outside the box edge reports Inf" begin
        box = 9
        psf = GaussMLE.to_pixel_units(GaussianXYNB(0.13f0), 0.1f0)
        truth(x, y) = GaussMLE.Params{4}(x, y, 5000.0f0, 10.0f0)
        mu(p) = Float32[
            GaussMLE.evaluate_psf(psf, i, j, p) for i in 1:box, j in 1:box
        ]
        Random.seed!(11)
        # The first emitter is 2 px beyond the edge (x = 0.5 - 2), the second is centered.
        data = cat(
            Float32.(poisson_noise(mu(truth(-1.5f0, 5.0f0)))),
            Float32.(poisson_noise(mu(truth(5.0f0, 5.0f0)))); dims = 3
        )
        camera = IdealCamera(32, 32, 0.1f0)
        batch = ROIBatch(data, Int32[1, 12], Int32[1, 1], Int32[1, 2], camera)
        smld, _ = fit(batch; backend = :cpu, iterations = 100)
        pinned, centered = smld.emitters
        @test (pinned.σ_x, pinned.σ_y, pinned.σ_photons, pinned.σ_bg) ==
            ntuple(_ -> Inf32, 4)
        @test pinned.σ_xy == 0
        @test isfinite(pinned.x) && isfinite(pinned.photons)
        @test all(isfinite, (centered.σ_x, centered.σ_y, centered.σ_photons, centered.σ_bg))

        # A bound from the caller's constraints counts the same way.
        constraints = GaussMLE.ParameterConstraints{4}(
            GaussMLE.Params{4}(-1.0f0, -1.0f0, 1.0f0, 0.01f0),
            GaussMLE.Params{4}(3.0f0, 11.0f0, Inf32, Inf32),
            GaussMLE.Params{4}(1.0f0, 1.0f0, 100.0f0, 2.0f0),
        )
        smld, _ = fit(batch; backend = :cpu, iterations = 100, constraints)
        @test smld.emitters[2].σ_x == Inf32  # centered at x = 5, held at the upper bound 3
        @test isfinite(smld.emitters[2].x)
    end

    @testset "a fit that found no photons reports Inf" begin
        # An empty ROI ends on the lower bound of 1 photon, at the center of the box. It came
        # back as a spot with an uncertainty of 178 nm and a p-value of 1.
        spline = SplinePSFModel(
            (x, y, z) -> exp(-(x^2 + y^2) / (2 * (0.13 + 0.05z)^2)) / (0.13 + 0.05z)^2;
            pixel_size = 0.1, z_range = (-0.4, 0.4)
        )
        astig = AstigmaticXYZNB{Float32}(0.13, 0.13, 0.05, -0.05, 0.01, -0.01, 0.2, 0.4)
        empty = zeros(Float32, 11, 11, 1)
        for model in (GaussianXYNB(0.13f0), GaussianXYNBS(), GaussianXYNBSXSY(), astig, spline)
            smld, _ = fit(empty, GaussMLEConfig(; psf_model = model, backend = :cpu))
            e = only(smld.emitters)
            @test e.photons == 1
            @test (e.σ_x, e.σ_y, e.σ_photons, e.σ_bg) == ntuple(_ -> Inf32, 4)
        end
        # A photon count the caller holds fixed is not a bound hit
        c = GaussMLE.default_constraints(GaussianXYNB(0.13f0), 11)
        known = typeof(c)(
            Base.setindex(c.lower, 500.0f0, 3), Base.setindex(c.upper, 500.0f0, 3), c.max_step
        )
        batch = generate_roi_batch(
            IdealCamera(32, 32, 0.1f0), GaussianXYNB(0.13f0);
            true_params = [6; 6; 500; 5;;], seed = 1
        )
        smld, _ = fit(batch; backend = :cpu, constraints = known)
        @test isfinite(only(smld.emitters).σ_x) && only(smld.emitters).σ_photons == 0
    end

    @testset "a spline fit with a PSF cut off inside its ROI reports Inf" begin
        # A PSF 0.5 um wide, its table 1.125 um to each side: for an emitter 1.5 pixels from the
        # left of an 11-pixel box the last column is beyond it. The fit took the PSF for 0
        # there and put the emitter 30 nm off, with an uncertainty of 26 nm.
        wide(x, y, z) = exp(-(x^2 + y^2) / (2 * 0.5^2)) / (2π * 0.5^2)
        narrow(x, y, z) = exp(-(x^2 + y^2) / (2 * 0.13^2)) / (2π * 0.13^2)
        # emitters at `positions` in x, in focus, fitted with z held there
        function edge_fits(model, width, pixel, positions; photons = 5000, box = 11)
            pixel_model = GaussMLE.to_pixel_units(GaussianXYNB(Float32(width)), Float32(pixel))
            rois = Float32[
                GaussMLE.evaluate_psf(
                    pixel_model, i, j, GaussMLE.Params{4}(x, (box + 1) / 2, photons, 5)
                ) for i in 1:box, j in 1:box, x in positions
            ]
            c = GaussMLE.default_constraints(model, box)
            in_focus = typeof(c)(
                Base.setindex(c.lower, 0.0f0, 3), Base.setindex(c.upper, 0.0f0, 3), c.max_step
            )
            fitter = GaussMLEConfig(; psf_model = model, backend = :cpu, constraints = in_focus)
            es = first(fit(rois, fitter)).emitters
            return [(e.σ_x, abs(e.x - (x - 0.5) * pixel)) for (e, x) in zip(es, positions)]
        end
        # every fit either is right, to a fifth of its uncertainty, or says that it is not
        honest(fits) = all(((σ, error),) -> σ == Inf32 || error < 0.2σ, fits)
        spline(f; kw...) = SplinePSFModel(f; z_range = (-0.5, 0.5), kw...)
        positions = 1.0:0.25:6.0

        short = edge_fits(spline(wide; pixel_size = 0.125, lateral_range = 1.0), 0.5, 0.125, positions)
        @test honest(short)
        @test short[3][1] == Inf32 && isfinite(short[end][1])
        # (box + 1) pixels reach every position the default bounds allow
        long = edge_fits(spline(wide; pixel_size = 0.125, lateral_range = 1.5), 0.5, 0.125, positions)
        @test honest(long) && all(isfinite ∘ first, long)

        # A PSF on a grid of its own: the average over a pixel at the grid's edge takes in the
        # zeros beyond it, so the table ends half a pixel earlier than its radius.
        r = -0.9:0.05:0.9
        grid = SplinePSF([wide(x, y, 0) for y in r, x in r, _ in 1:5], r, r, -0.5:0.25:0.5)
        cut = edge_fits(SplinePSFModel(grid; pixel_size = 0.1), 0.5, 0.1, positions; photons = 20000)
        @test honest(cut)
        @test cut[5][1] == Inf32 && isfinite(cut[end][1])

        # A PSF that has died away where its table ends loses nothing
        focus = edge_fits(spline(narrow; pixel_size = 0.1), 0.13, 0.1, 1.0:0.25:11.0; box = 21)
        @test honest(focus) && all(isfinite ∘ first, focus)
    end
end
