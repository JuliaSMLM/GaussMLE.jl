# The bead calibration of the 3D page (docs/src/examples/astigmatic.md), run as printed there
# and with the pixel size of another camera put in its place: its `calibration` blocks
# simulate beads of 12,000 photons on a background of 8 and dye spots of about 1,500 photons on
# 10 from an astigmatic diffraction PSF, which is not a Gaussian, and calibrate
# AstigmaticXYZNB. The calibration then has to give the right heights for new dye spots fitted
# with their camera. With the bead widths as recorded those come out up to 35 nm too close to
# focus, and nothing in the bead widths or their curves shows it; a recipe that leaves the
# camera's pixel size out is up to 149 nm off on other pixels, and its own check passes.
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

# Runs the blocks in a module of their own, with the line of the pixel size replaced
function run_page(blocks, page, pixel_size)
    recipe = Module(:Recipe)
    redirect_stdout(devnull) do
        for block in blocks
            code = replace(
                block, r"^pixel_size = 0\.1 "m => "pixel_size = $pixel_size "
            )
            Base.include_string(recipe, code, page)
        end
    end
    return recipe
end

@testset "Bead calibration of the 3D page" begin
    page = joinpath(pkgdir(GaussMLE), "docs", "src", "examples", "astigmatic.md")
    blocks = example_blocks(page, "calibration")
    @test length(blocks) >= 4
    @test count("\npixel_size = 0.1 ", blocks[1]) == 1
    zs = collect(-0.4:0.1:0.4)
    n = 500
    ids = ones(Int32, n)
    for pixel_size in (0.1, (0.1313, 0.1258))
        @testset "pixels of $pixel_size µm" begin
            recipe = run_page(blocks, page, pixel_size)
            # The simulated focus is at 0.57 µm on the stage's scale
            @test abs(recipe.focus - 0.57) < 0.02
            Random.seed!(7)
            camera = IdealCamera(64, 64, pixel_size)
            batches = map(zs) do z
                data = Base.invokelatest(
                    recipe.simulate, recipe.psf, fill(z, n), fill(1500.0, n), 10.0
                )
                ROIBatch(data, ids, ids, ids, camera)
            end
            heights(model) = map(batches) do batch
                smld, _ = fit(batch; psf_model = model, backend = :cpu)
                [e.z for e in smld.emitters], [e.σ_z for e in smld.emitters]
            end

            errors = [median(z) for (z, _) in heights(recipe.psf_model)] .- zs
            @test maximum(abs, errors) < 0.022
            @test abs(cov(zs, errors) / var(zs)) < 0.04

            # The spline of the same page needs no matching, and its σ_z is the scatter.
            spline = heights(recipe.spline.psf_model)
            @test maximum(abs, [median(z) for (z, _) in spline] .- zs) < 0.008
            @test 0.9 < mean(std((z .- median(z)) ./ σ) for (z, σ) in spline) < 1.1
        end
    end
end
