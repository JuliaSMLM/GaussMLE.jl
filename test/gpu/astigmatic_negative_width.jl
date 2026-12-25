using Test, GaussMLE, SMLMData, Statistics

# A calibration whose width polynomial goes negative inside the default z bounds (±1 µm): a
# trial there took the square root of a negative number, which on a GPU throws and ended the
# fit of the whole batch.
@testset "an astigmatic calibration without a width at some z fits on the GPU" begin
    model = AstigmaticXYZNB{Float32}(0.13, 0.13, 0, 0, -0.3, -0.3, 0.2, 0.4)
    n = 20_000
    θ = repeat(Float32[6, 6, 0, 100, 10], 1, n)
    θ[3, :] .= range(-0.2f0, 0.2f0, n)
    batch = generate_roi_batch(
        IdealCamera(64, 64, 0.1f0), model; true_params = θ, seed = 2,
        corners = ones(Int32, 2, n)
    )
    gpu, gpu_info = fit(batch; psf_model = model, backend = :gpu)
    cpu, cpu_info = fit(batch; psf_model = model, backend = :cpu)
    @test gpu_info.backend == :gpu
    # every fit ends where both widths exist
    has_width(z) = all(u -> 1 + u^2 - 0.3 * u^4 > 0, ((z - 0.2) / 0.4, (z + 0.2) / 0.4))
    @test all(e -> has_width(e.z), gpu.emitters)
    @test gpu_info.n_converged > 0.98n
    same = count(zip(gpu.emitters, cpu.emitters)) do (g, c)
        g.σ_z == c.σ_z == Inf || abs(g.z - c.z) < 0.1 * min(g.σ_z, c.σ_z)
    end
    @test same > 0.98n
end
