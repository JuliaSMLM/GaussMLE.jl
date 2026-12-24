# The bead calibration of the 3D page (docs/src/examples/astigmatic.md), run as printed there:
# its `calibration` blocks simulate beads of 12,000 photons on a background of 8 and dye spots
# of about 1,500 photons on 10 from an astigmatic diffraction PSF, which is not a Gaussian, and
# calibrate AstigmaticXYZNB. The calibration then has to give the right heights for new dye
# spots. With the bead widths as recorded those come out up to 32 nm too close to focus (slope
# of fitted on true height 0.91), and nothing in the bead widths or their curves shows it.
using Test, GaussMLE, SMLMData, Random, Statistics

# The code of a page's `@example <name>` blocks, in order.
function example_blocks(page, name)
    blocks, inside = String[], false
    for line in eachline(page)
        if startswith(line, "```")
            inside = line == "```@example $name"
            inside && push!(blocks, "")
        elseif inside
            blocks[end] *= line * "\n"
        end
    end
    return blocks
end

# Median error of the fitted height at each true height, in microns.
function height_errors(psf_model, images)
    return map(images) do (z, data)
        smld, _ = fit(data, GaussMLEConfig(; psf_model, backend = :cpu))
        median(e.z for e in smld.emitters) - z
    end
end

@testset "Bead calibration of the 3D page" begin
    page = joinpath(pkgdir(GaussMLE), "docs", "src", "examples", "astigmatic.md")
    blocks = example_blocks(page, "calibration")
    @test length(blocks) >= 4
    recipe = Module(:Recipe)
    redirect_stdout(devnull) do
        for block in blocks
            Base.include_string(recipe, block, page)
        end
    end

    Random.seed!(7)
    zs = -0.4:0.1:0.4
    images = map(zs) do z
        data = Base.invokelatest(
            recipe.simulate, recipe.psf, fill(z, 500), fill(1500.0, 500), 10.0
        )
        return z => data
    end
    slope(errors) = 1 + cov(collect(zs), errors) / var(collect(zs))

    errors = height_errors(recipe.psf_model, images)
    @test maximum(abs, errors) < 0.018
    @test abs(slope(errors) - 1) < 0.025

    # The spline of the same page needs no matching, and its σ_z is the scatter.
    spline = recipe.spline.psf_model
    @test maximum(abs, height_errors(spline, images)) < 0.008
    ratios = map(images) do (z, data)
        smld, _ = fit(data, GaussMLEConfig(psf_model = spline, backend = :cpu))
        fitted_z = [e.z for e in smld.emitters]
        std((fitted_z .- median(fitted_z)) ./ [e.σ_z for e in smld.emitters])
    end
    @test 0.9 < mean(ratios) < 1.1
end
