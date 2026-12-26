# 3D Astigmatic Fitting

This example demonstrates 3D localization using the `AstigmaticXYZNB` model, which uses a cylindrical lens to encode z-position in the ellipticity of the PSF.

## Theory

### Astigmatic PSF Model

A cylindrical lens introduces astigmatism, causing the PSF to have different focal planes for the x and y directions. The PSF widths vary with z according to:

```math
\sigma_x(z) = \sigma_{x0} \sqrt{\alpha_x(z)} \quad \text{where} \quad \alpha_x(z) = 1 + \left(\frac{z-\gamma}{d}\right)^2 + A_x\left(\frac{z-\gamma}{d}\right)^3 + B_x\left(\frac{z-\gamma}{d}\right)^4
```

```math
\sigma_y(z) = \sigma_{y0} \sqrt{\alpha_y(z)} \quad \text{where} \quad \alpha_y(z) = 1 + \left(\frac{z+\gamma}{d}\right)^2 + A_y\left(\frac{z+\gamma}{d}\right)^3 + B_y\left(\frac{z+\gamma}{d}\right)^4
```

The x and y focal minima occur at z=+γ and z=−γ respectively. For the calibration below, negative z gives σx > σy and positive z gives σy > σx; the PSF is approximately circular near zero. The fitter uses this ellipticity to determine z.

### Parameter Meanings

| Parameter | Description | Curves shown next | Diffraction spot calibrated below |
|-----------|-------------|-------------------|-----------------------------------|
| `σx₀`, `σy₀` | In-focus PSF widths | 0.13 μm | 0.09 μm |
| `γ` | Half-distance between x and y focal planes | 0.15 μm | 0.18 μm |
| `d` | Depth-of-field parameter (scales z dependence) | 0.4 μm | 0.28 μm |
| `Ax`, `Ay` | Cubic correction coefficients | 0.05, -0.05 | 0.24 (`Ax`) |
| `Bx`, `By` | Quartic correction coefficients | 0.01, -0.01 | 0.31 (`Bx`) |

Measure your own on beads; the check of the heights decides whether they are right.

The focal plane offset `γ` determines the separation between the two astigmatic foci. A larger `γ` gives a better z precision near focus, not far from it, and reduces the usable z range.

## PSF Calibration Curve and Shape

The following shows how σx and σy vary with z, along with PSF images at different z positions:

```@example astig
using CairoMakie

# Astigmatic PSF parameters
σx₀, σy₀ = 0.13, 0.13   # in-focus widths (μm)
Ax, Ay = 0.05, -0.05    # cubic coefficients
Bx, By = 0.01, -0.01    # quartic coefficients
γ = 0.15                 # focal plane offset (μm)
d = 0.4                  # depth scale (μm)

# Compute sigma at given z
function compute_sigma(z)
    α_x = 1 + ((z - γ)/d)^2 + Ax*((z - γ)/d)^3 + Bx*((z - γ)/d)^4
    α_y = 1 + ((z + γ)/d)^2 + Ay*((z + γ)/d)^3 + By*((z + γ)/d)^4
    return σx₀ * sqrt(α_x), σy₀ * sqrt(α_y)
end

# Generate PSF image at given z
function make_psf_image(z; imgsize=31, pixel=0.1)
    img = zeros(Float32, imgsize, imgsize)
    center = (imgsize + 1) / 2
    sx, sy = compute_sigma(z)
    sx_pix, sy_pix = sx / pixel, sy / pixel
    for j in 1:imgsize, i in 1:imgsize
        x, y = j - center, i - center
        img[i,j] = exp(-x^2/(2sx_pix^2) - y^2/(2sy_pix^2))
    end
    return img
end

# Create combined figure
fig = Figure(size=(700, 500))

# Top row: PSF images at different z
z_positions = [-1.0, -0.5, 0.0, 0.5, 1.0]
for (idx, z) in enumerate(z_positions)
    ax = Axis(fig[1, idx], title="z = $z μm", aspect=1,
              titlesize=12, yreversed=true)
    hidedecorations!(ax)
    hidespines!(ax)
    img = make_psf_image(z)
    heatmap!(ax, img', colormap=:inferno)  # transpose for proper x/y orientation
end

# Bottom: sigma vs z curve
ax_curve = Axis(fig[2, 1:5],
    xlabel="z position (μm)",
    ylabel="PSF width σ (μm)",
    title="Calibration Curve"
)

z_range = range(-1.2, 1.2, length=200)
sigmas = [compute_sigma(z) for z in z_range]
σx_vals = [s[1] for s in sigmas]
σy_vals = [s[2] for s in sigmas]

lines!(ax_curve, collect(z_range), σx_vals, label="σx", linewidth=2, color=:blue)
lines!(ax_curve, collect(z_range), σy_vals, label="σy", linewidth=2, color=:red)

# Mark the z positions shown in images
for z in z_positions
    sx, sy = compute_sigma(z)
    scatter!(ax_curve, [z], [sx], color=:blue, markersize=10)
    scatter!(ax_curve, [z], [sy], color=:red, markersize=10)
end

axislegend(ax_curve, position=:ct)
rowsize!(fig.layout, 1, Relative(0.35))

save("astigmatic_psf.png", fig)
nothing # hide
```

![Astigmatic PSF shapes and widths versus z](astigmatic_psf.png)

For the displayed calibration, at z < 0 the PSF is elongated horizontally (σx > σy). At z > 0, it's elongated vertically (σy > σx). The crossing point near z=0 is where the PSF is most circular. The fitter uses this ellipticity to determine z position.

## Basic 3D Fitting

```julia
using GaussMLE
using Statistics

# Camera and PSF setup
camera = IdealCamera(0:1023, 0:1023, 0.1)  # 100nm pixels

psf = AstigmaticXYZNB{Float32}(
    0.13f0, 0.13f0,   # σx₀, σy₀
    0.05f0, -0.05f0,  # Ax, Ay
    0.01f0, -0.01f0,  # Bx, By
    0.15f0, 0.4f0     # γ, d
)

# Generate test data
batch = generate_roi_batch(camera, psf, n_rois=500, roi_size=13)

# Fit
fitter = GaussMLEConfig(psf_model=psf)
smld, info = fit(batch, fitter)

# Access 3D positions (Emitter3DFitGaussMLE type)
x_pos = [e.x for e in smld.emitters]
y_pos = [e.y for e in smld.emitters]
z_pos = [e.z for e in smld.emitters]

println("Fitted $(length(smld.emitters)) localizations")
println("Z range: $(round(minimum(z_pos), digits=3)) to $(round(maximum(z_pos), digits=3)) μm")
println("Mean z precision: $(round(mean([e.σ_z for e in smld.emitters])*1000, digits=1)) nm")
```

## Output: Emitter3DFit

The `AstigmaticXYZNB` model returns `Emitter3DFitGaussMLE` emitters with:

| Field | Description | Units |
|-------|-------------|-------|
| `x`, `y`, `z` | 3D position | microns |
| `photons` | Total signal | photons (IdealCamera), electrons (sCMOS) |
| `bg` | Background level | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `σ_x`, `σ_y`, `σ_z` | Position uncertainties (CRLB) | microns |
| `σ_xy`, `σ_xz`, `σ_yz` | Position covariances (off-diagonal of Fisher matrix inverse) | microns² |
| `σ_photons` | Signal uncertainty | photons (IdealCamera), electrons (sCMOS) |
| `σ_bg` | Background uncertainty | photons/pixel (IdealCamera), electrons/pixel (sCMOS) |
| `pvalue` | Goodness-of-fit p-value (Pearson χ² statistic, df = pixels − fitted parameters) | 0-1 |

## Quality Filtering

Filter 3D localizations by precision:

```julia
using GaussMLE

# Fit data
fitter = GaussMLEConfig(psf_model=psf)
smld, info = fit(batch, fitter)

# Filter by z precision (typically worse than xy)
good_z = @filter(smld, σ_z < 0.050)  # z precision < 50nm

# Combined precision filter
precise = @filter(smld, σ_x < 0.020 && σ_y < 0.020 && σ_z < 0.040)

println("Kept $(length(precise.emitters))/$(length(smld.emitters)) with good 3D precision")
```

### Heights of the Wrong Sign

A spot at -z has nearly the image of one at +z with its two widths exchanged. With few photons or
weak astigmatism the noise can make the image fit better at the mirrored height. Such a fit has z
of the wrong sign, a finite `σ_z` and in nearly every case a good p-value, so no filter on them
finds it. The share of such fits, in 20,000 simulated spots 0.3 μm from focus on a background of 10
per pixel:

| Calibration | 300 photons | 500 photons | 1,000 photons |
|-------------|-------------|-------------|---------------|
| `γ` 0.15, `d` 0.4 (this page) | 2.4 % | 0.1 % | 0 % |
| `γ` 0.1, `d` 0.45 | 11 % | 3 % | 0.1 % |
| `γ` 0.05, `d` 0.4, `Bx`, `By` 0.3 | 17 % | 7 % | 0.6 % |

Nearer to focus the share is larger: at 0.2 μm it was 4, 14 and 22 % at 300 photons. Simulate your
own calibration at the photons and background of your movie, with
[`generate_roi_batch`](@ref) and its `true_params`, and drop with a cut on `photons` the spots
that are too dim for it.

## Calibration from Beads

`AstigmaticXYZNB` needs the two width curves of your microscope: `σx₀`, `σy₀`, `Ax`, `Ay`,
`Bx`, `By`, `γ` and `d`. They come from a stack of bead images at known heights: match the
background of the images to the dye, measure σx and σy, fit the two curves and the height of
focus, and check the heights on the beads.

### Why the background has to match

The spot of a microscope is not a Gaussian. The widths of the Gaussian that fits it best depend
on how much of the spot's faint outer part stands out of the background, so they depend on the
background per photon. Beads are bright and have little of it, and a dye has more. Widths
measured on beads as recorded therefore do not hold for the dye. Three
simulations of diffraction spots within 0.4 μm of focus show it: 1,500 photons on a background
of 10 per pixel with an astigmatism of 0.4 rad, the same with 0.25 rad, and 800 photons on 20
with 0.4 rad. The dye spots came out up to 33, 43 and 61 nm too close to focus, while the bead
widths and their curves looked right. On spots drawn from the Gaussian model itself the error
is below 2 nm.

A constant added to the bead images raises their background per photon to that of the dye. It
costs no light, and in the same simulations it gave the same calibration as dimming the bead
images at random to the brightness of the dye. Beads recorded with the photons and the
background of the dye need no constant.

### The data

`beads` holds one box per bead image and `heights` the height of the bead in each, on the
stage's own scale. The zero of that scale can be anywhere, but not its direction: `heights` must
grow as the bead moves away from the objective, which is the direction of z in the fits. **If the
objective was moved instead of the sample, and its reading grows toward the sample, use
`heights = -readings`.** With the wrong direction every fitted z has the wrong sign, and the check
of the heights below does not show it, because it uses the same readings. Record the beads to at
least 0.5 μm on both sides of focus.

`spots` holds boxes around single molecules of the movie, whose heights are not known. All images
are in photoelectrons, `gain .* (counts .- offset)`, with y as the first index and x as the second.
Here they are simulated, with an astigmatic diffraction spot that is not Gaussian; put your own
images in their place, and set the pixel size of your camera and a box about 1.3 μm wide:

```@example calibration
using GaussMLE, LsqFit, Statistics
using MicroscopePSFs, SMLMSim, SMLMData, Random

pixel_size = 0.1                             # μm; a tuple (x, y) for pixels that are not square
box = 13                                     # side of a box, in pixels: about 1.3 μm

# Boxes with the camera's pixel size: a plain array would be fitted as 0.1 μm pixels
camera = IdealCamera(box, box, pixel_size)
as_batch(images) =
    (one = ones(Int32, size(images, 3)); ROIBatch(images, one, one, one, camera))

# --- The simulation, in place of your images ---
Random.seed!(1)
aberration = ZernikeCoefficients(15)
aberration.phase[6] = 0.4                    # astigmatism
psf = SplinePSF(ScalarPSF(1.4, 0.67, 1.518; zernike_coeffs = aberration),
    -1.4:0.05:1.4, -1.4:0.05:1.4, -0.7:0.1:0.7)     # x, y, z; z must reach the farthest bead

# One image per height z above focus, the emitter anywhere in the central pixel
function simulate(psf, z, photons, background)
    n = length(z)
    place(size) = (box ÷ 2 + rand()) * size
    emitters = [Emitter3DFit{Float64}(place(first(pixel_size)), place(last(pixel_size)), z[k],
                    photons[k], zeros(6)...; frame = k) for k in 1:n]
    images, _ = gen_images(BasicSMLD(emitters, camera, n, 1), psf;
        bg = background, poisson_noise = true)
    return Float32.(images)
end

heights = repeat(0.0:0.05:1.2; inner = 5)    # μm, five beads at each height; focus is at 0.57
beads = simulate(psf, heights .- 0.57, fill(12_000.0, length(heights)), 8.0)
spots = simulate(psf, 0.8 .* rand(600) .- 0.4, 500 .+ 1000 .* randexp(600), 10.0)
nothing # hide
```

### Match the background

The brightest pixel of a bead is brightest near focus, which gives a first guess of the height of
focus. Fit the beads and the spots with two free widths, then add the background that the beads
lack:

```@example calibration
free_widths(images) =
    first(fit(as_batch(images), GaussMLEConfig(psf_model = GaussianXYNBSXSY()))).emitters
bead_fits, spot_fits = free_widths(beads), free_widths(spots)

peak(h) = median(maximum(beads[:, :, k]) for k in findall(==(h), heights))
near_focus = argmax(peak, unique(heights))
used = abs.(heights .- near_focus) .<= 0.5   # μm: the heights of the movie and 0.1 more

bead_photons = median(e.photons for e in bead_fits[used])
bead_background = median(e.bg for e in bead_fits[used])
background_per_photon = median(e.bg / e.photons for e in spot_fits)
added = bead_photons * background_per_photon - bead_background
matched = beads[:, :, used] .+ Float32(added)
println("added to every pixel: ", round(added; digits = 1), " photoelectrons")
```

Read noise acts as background. On an sCMOS camera, use `(e.bg + readnoise^2) / e.photons` for the
dye, with the read noise in electrons. (With 3 electrons on a background of 5, the largest error
was 12 nm with this term and 23 nm without.) A negative `added` means that the beads have more
background per photon than the dye: record brighter beads.

### Fit the curves

The height of focus is fitted with the curves. A width that stopped at its limit of 5 pixels is
left out: such a fit reports infinite uncertainties.

```@example calibration
matched_fits = free_widths(matched)
good = [isfinite(e.σ_x) for e in matched_fits]
h = heights[used][good]
σx = [e.σx for e in matched_fits[good]]
σy = [e.σy for e in matched_fits[good]]

width(z, σ0, A, B, γ, d) =
    (u = (z - γ) / d; σ0 * sqrt(max(1 + u^2 + A * u^3 + B * u^4, 1e-6)))
function curves(h, p)                        # p: σx₀, σy₀, Ax, Ay, Bx, By, γ, d, focus
    z = h .- p[9]
    return [width.(z, p[1], p[3], p[5], p[7], p[8]); width.(z, p[2], p[4], p[6], -p[7], p[8])]
end
low = h .< near_focus
γ_start = mean(σx[low]) > mean(σy[low]) ? 0.15 : -0.15   # negative: lens turned by 90 degrees
start = [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, γ_start, 0.4, near_focus]
p = coef(curve_fit(curves, h, [σx; σy], start))
psf_model = AstigmaticXYZNB{Float32}(p[1:8]...)
focus = p[9]
println("σx₀, σy₀, Ax, Ay, Bx, By, γ, d = ", round.(p[1:8]; digits = 3))
println("focus at ", round(focus; digits = 3), " μm on the stage's scale")
```

### Check the heights

Fit the matched beads with the calibration and compare with the heights you set. The fitted z is
the height above focus:

```@example calibration
checked = first(fit(as_batch(matched), GaussMLEConfig(; psf_model))).emitters
for stage in unique(heights[used])[1:2:end]
    error = median(e.z for e in checked[heights[used] .== stage]) - (stage - focus)
    println("z = ", round(stage - focus; digits = 2), " μm: error ",
        round(1000 * error; digits = 1), " nm")
end
```

Use the range of heights in which the error is small enough for your question, and set the z
bounds to it ([Models](@ref)). What is left here is mostly the curves' own misfit: their formula
does not follow the widths of a diffraction spot exactly, and less so far from focus, so fit them
no farther out than the movie needs. In the three simulations above, with four sets of bead images
each, the largest error of the dye spots was then 11 to 20, 11 to 15 and 8 to 9 nm. Spots with a
different background per photon than the one you matched keep part of the error: up to 22 nm at
half the photons and 33 nm at twice.

The heights are those of the bead above the focal plane, not of the stage. With an oil objective
and a sample in water the two do not move by the same distance, and this recipe does not correct
that.

### When to trust `σ_z`

`σ_z` is the Cramér-Rao bound for a spot of exactly the shape of the model. It is the scatter of
repeated measurements when the shape is right, and it never contains the error of the
calibration. The same three simulations, at nine heights within 0.4 μm of focus, 2,000 spots each:

| Fit | Spots | Scatter of z / `σ_z` | Fits with `pvalue` < 0.05 |
|-----|-------|----------------------|---------------------------|
| `AstigmaticXYZNB`, matched | drawn from the model | 0.94 to 1.08 | 4 to 6 % |
| `AstigmaticXYZNB`, matched | diffraction, 1,500 photons on 10 | 1.01 to 1.66 | 29 to 66 % |
| `AstigmaticXYZNB`, matched | diffraction, 800 photons on 20 | 1.07 to 1.49 | 8 to 14 % |
| `SplinePSFModel` | diffraction, all three | 0.96 to 1.05 | 4 to 6 % |

The scatter exceeds `σ_z` most near ±0.2 μm. `σ_x` and `σ_y` were right to 8 % in every row.

You can trust `σ_z` as a precision when the model describes the spot, and the p-values test
that: about 5 % of the fits of single molecules then lie below 0.05. A much larger share means
that the model does not describe the spots, and then `σ_z` is usually too small. A share near 5 %
is no proof for dim spots, as the third row shows.
Otherwise use `σ_z` of `AstigmaticXYZNB` to rank and filter, and measure the factor on your
microscope before you weight, merge or test distances with it: record beads at the brightness of
the dye, many frames at each of a few heights, and divide the scatter of z of one bead by its
median `σ_z`. A fit on a bound or with a singular Fisher matrix reports `σ_z = Inf`.

### Spline fit instead

A tabulated PSF has the shape of the spot, so nothing has to be matched. [`SplinePSFModel`](@ref)
takes a PSF measured from a bead stack (see [Models](@ref)) or, as here, a calculated one:

```@example calibration
spline = GaussMLEConfig(psf_model = SplinePSFModel(psf; pixel_size))
astigmatic = GaussMLEConfig(; psf_model)
for z in (-0.4, -0.2, 0.0, 0.2, 0.4)
    dye = simulate(psf, fill(z, 500), fill(1500.0, 500), 10.0)
    for (name, fitter) in ("matched calibration" => astigmatic, "spline" => spline)
        fits = first(fit(as_batch(dye), fitter)).emitters
        error = median(e.z for e in fits) - z
        println("z = ", z, " μm, ", name, ": error ", round(1000 * error; digits = 1), " nm")
    end
end
```

Here the spline is the PSF that made the spots, the best case; a measured PSF adds its own error.
Use the spline when you need heights better than about 20 nm, a `σ_z` you can use as it stands,
or spots of very different brightness in one calibration.

## Z Localization Precision

Z precision depends on photon count and PSF parameters:

```julia
using GaussMLE
using Statistics

camera = IdealCamera(0:1023, 0:1023, 0.1)
psf = AstigmaticXYZNB{Float32}(
    0.13f0, 0.13f0, 0.05f0, -0.05f0, 0.01f0, -0.01f0, 0.15f0, 0.4f0
)

# Compare precision at different z positions
fitter = GaussMLEConfig(psf_model=psf)

for target_z in [-0.3, 0.0, 0.3]
    true_params = repeat(reshape(Float32[7, 7, target_z, 1000, 10], 5, 1), 1, 200)
    batch = generate_roi_batch(
        camera, psf, n_rois=200, roi_size=13, true_params=true_params
    )
    smld, info = fit(batch, fitter)

    σ_xy = mean([sqrt(e.σ_x^2 + e.σ_y^2)/sqrt(2) for e in smld.emitters])
    σ_z = mean([e.σ_z for e in smld.emitters])

    println("Mean xy precision: $(round(σ_xy*1000, digits=1)) nm")
    println("Mean z precision: $(round(σ_z*1000, digits=1)) nm")
end
```

Here `σ_z` is 3 to 6 times the uncertainty of x and y. Within 0.4 μm of focus it was 2.5 to 4 times
with strong astigmatism (`γ` 0.3, `d` 0.35), the least at focus, and 4 to 10 times with weak
(`γ` 0.1, `d` 0.45), the most at focus.

## Next Steps

- See [Models](@ref) for comparison with 2D models
- Learn about [GPU Support](@ref) for fitting large 3D datasets
- Check the [API Reference](@ref) for all `AstigmaticXYZNB` options
