# The bead calibration of the 3D page (docs/src/examples/astigmatic.md), run as printed there
# and with the pixel size of another camera put in its place: its `calibration` blocks
# simulate beads of 12,000 photons on a background of 8 and dye spots of about 1,500 photons on
# 10 from an astigmatic diffraction PSF, which is not a Gaussian, and calibrate
# AstigmaticXYZNB. The calibration then has to give the right heights for new dye spots fitted
# with their camera. With the bead widths as recorded those come out up to 35 nm too close to
# focus, and nothing in the bead widths or their curves shows it; a recipe that leaves the
# camera's pixel size out is up to 149 nm off on other pixels, and its own check passes.
# The third case is a stack that reaches 1.2 µm from focus, where a bead overfills a 13-pixel box
# of 0.065 µm pixels: a first guess of focus from the smallest fitted widths took a fragment of
# such a bead for the focus and put the dye 274 nm off.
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

# Runs the blocks in a module of their own, with the line of the pixel size replaced and, for a
# tall stack, the heights of the beads, the simulated focus and the depth of the simulated PSF
const TALL_STACK = (
    "0.0:0.05:1.2;" => "0.0:0.05:2.4;", "heights .- 0.57" => "heights .- 1.17",
    "-0.7:0.1:0.7)" => "-1.3:0.1:1.3)",
)
function run_page(blocks, page, pixel_size, changes)
    recipe = Module(:Recipe)
    redirect_stdout(devnull) do
        for block in blocks
            code = replace(
                block, r"^pixel_size = 0\.1 "m => "pixel_size = $pixel_size ", changes...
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
    @test all(change -> count(change.first, blocks[1]) == 1, TALL_STACK)
    zs = collect(-0.4:0.1:0.4)
    n = 500
    ids = ones(Int32, n)
    for (name, pixel_size, changes, focus) in (
            ("the page as printed", 0.1, (), 0.57),
            ("pixels that are not square", (0.1313, 0.1258), (), 0.57),
            ("a tall stack and small pixels", 0.065, TALL_STACK, 1.17),
        )
        @testset "$name" begin
            recipe = run_page(blocks, page, pixel_size, changes)
            # `focus` is the simulated height of focus on the stage's scale
            @test abs(recipe.focus - focus) < 0.02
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
