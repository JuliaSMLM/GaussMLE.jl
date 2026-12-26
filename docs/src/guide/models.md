# Models

GaussMLE.jl provides six PSF model types, including `SplinePSFModel` for calibrated
tabulated or learned 3D PSFs. All models run on CPU and GPU. Each differs in which
parameters are fitted versus fixed.

Write the numbers of a Gaussian or astigmatic model as `Float32` (`0.13f0`): a `Float64` model
cannot be fitted. The examples on this page fit `batch`, for which you can simulate ROIs:

```julia
using GaussMLE

camera = IdealCamera(512, 512, 0.1)  # 0.1 μm pixels
batch = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 1000)
```

## Available Models

### GaussianXYNB - Fixed Width 2D Gaussian

The most commonly used model with 4 fitted parameters:

- **x, y**: Blob center position
- **N**: Integrated signal (photons for IdealCamera, electrons for sCMOS)
- **bg**: Background counts per pixel

The PSF width (sigma) is **fixed** and specified at construction time.

```julia
using GaussMLE

# Create model with fixed sigma = 130nm
psf = GaussianXYNB(0.13f0)  # sigma in microns

# Use in fitter
fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)
```

**Use this model when:**
- PSF width is known from calibration
- PSF width is approximately constant across your dataset
- You want no more fitted parameters than you need
- Working with well-characterized microscopy systems

### GaussianXYNBS - Variable Width 2D Gaussian

Extended model with 5 fitted parameters:

- **x, y**: Blob center position
- **N**: Integrated signal (photons for IdealCamera, electrons for sCMOS)
- **bg**: Background counts per pixel
- **sigma**: PSF width (fitted)

```julia
using GaussMLE

# Create model - no fixed sigma needed
psf = GaussianXYNBS()

# Use in fitter
fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)

# Access fitted sigma from emitters
sigmas = [e.σ for e in smld.emitters]
sigma_uncertainties = [e.σ_σ for e in smld.emitters]
```

**Use this model when:**
- PSF width varies across your dataset
- You want to measure PSF variations
- PSF width is unknown
- Quality control (filter by PSF width)

The width is held between 0.3 and 5 pixels. A fit that ends on either limit reports infinite
uncertainties, for this model and for either width of `GaussianXYNBSXSY`; see the PSF width
example ([PSF Width Fitting Example](@ref)), which also shows how to raise the limit.

### GaussianXYNBSXSY - Anisotropic 2D Gaussian

Model with 6 fitted parameters for elliptical PSFs:

- **x, y**: Blob center position
- **N**: Integrated signal (photons for IdealCamera, electrons for sCMOS)
- **bg**: Background counts per pixel
- **sigma_x**: PSF width in x (fitted)
- **sigma_y**: PSF width in y (fitted)

```julia
using GaussMLE

# Create model - no fixed parameters
psf = GaussianXYNBSXSY()

# Use in fitter
fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)

# Access fitted PSF widths (σx, σy) and position uncertainties (σ_x, σ_y)
psf_widths_x = [e.σx for e in smld.emitters]
psf_widths_y = [e.σy for e in smld.emitters]
```

**Use this model when:**
- PSF is elliptical/anisotropic
- Optical aberrations cause asymmetric PSF
- Measuring PSF anisotropy for quality control

### AstigmaticXYZNB - 3D Astigmatic PSF

Model for 3D localization using engineered astigmatism (5 fitted parameters):

- **x, y**: Lateral position
- **z**: Axial position
- **N**: Integrated signal (photons for IdealCamera, electrons for sCMOS)
- **bg**: Background counts per pixel

The z-position is encoded in the PSF shape through astigmatism calibration parameters.
Measure them on beads as in [Calibration from Beads](@ref): widths of bright beads as recorded do
not hold for a dye, and `σ_z` can be smaller than the scatter of z.

```julia
using GaussMLE

# Create model with calibration parameters (all spatial params in microns)
psf = AstigmaticXYZNB{Float32}(
    0.13f0, 0.13f0,  # sigma_x0, sigma_y0: in-focus widths (microns)
    0.05f0, 0.05f0,  # Ax, Ay: cubic coefficients (dimensionless)
    0.3f0, 0.3f0,    # Bx, By: quartic coefficients (dimensionless)
    0.05f0,          # gamma: astigmatism offset (microns)
    0.4f0            # d: depth scale (microns)
)

# Use in fitter
fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)

# Access z-position from emitters
z_positions = [e.z for e in smld.emitters]
z_uncertainties = [e.σ_z for e in smld.emitters]
```

The PSF width varies with z according to:
```math
\sigma_x(z) = \sigma_{x0} \sqrt{1 + \left(\frac{z-\gamma}{d}\right)^2 + A_x\left(\frac{z-\gamma}{d}\right)^3 + B_x\left(\frac{z-\gamma}{d}\right)^4}
```
```math
\sigma_y(z) = \sigma_{y0} \sqrt{1 + \left(\frac{z+\gamma}{d}\right)^2 + A_y\left(\frac{z+\gamma}{d}\right)^3 + B_y\left(\frac{z+\gamma}{d}\right)^4}
```

The fit searches z within ±1 µm by default. With a negative `Bx` or `By` the polynomial under a
square root turns over away from the calibrated z and can go below zero. Below zero the model
has no width and the fit rejects such z. Between the turnover and there the widths shrink
again, so a second z can describe the same image about as well, and the fit can end there with
finite uncertainties and a good p-value. Set the z bounds to the calibrated range:

```julia
bounds = GaussMLE.default_constraints(psf, 11)  # the ROI size
lower, upper = collect(bounds.lower), collect(bounds.upper)
lower[3], upper[3] = -0.45, 0.45                # the calibrated z range (microns)
constraints = GaussMLE.ParameterConstraints{5}(lower, upper, bounds.max_step)
fitter = GaussMLEConfig(; psf_model = psf, constraints)
```

With few photons or weak astigmatism some fits end at -z instead of z, and neither `σ_z` nor the
p-value shows it; see [Heights of the Wrong Sign](@ref).

**Use this model when:**
- You have a cylindrical lens or other astigmatism
- You need z-position information
- You have calibrated the PSF-z relationship

### SplinePSFModel - Tabulated 3D PSF

A 3D model (x, y, z, N, bg) backed by a tabulated PSF: a measured or learned PSF, such as a
MicroscopePSFs `SplinePSF` written by PSFLearning's `save_psf`. The callable supplies the point
PSF; GaussMLE integrates it over each camera pixel. z is in microns throughout, and the model
runs on CPU (POCL), CUDA and AMDGPU from the same pixel-integral table and fitting kernel.

```julia
using GaussMLE, MicroscopePSFs

psf = load_psf("psf.h5")                       # a 3D SplinePSF, in microns
model = SplinePSFModel(psf; pixel_size = 0.1)  # z_range defaults to the spline's own range
smld, info = fit(batch; psf_model = model)     # GPU when available, otherwise CPU
```

Any callable `(x, y, z)` in microns works as well, without MicroscopePSFs:
`SplinePSFModel(f; pixel_size, z_range)`. `pixel_size` accepts a `Real` for square pixels
or an `(x, y)` tuple for rectangular pixels, for example `(0.1313, 0.1258)` in microns.
The model stores both sizes as a Float32 tuple, and `fit(::ROIBatch)` rescales each axis
to the camera's own spacing.

`lateral_range` must cover the half-diagonal of the ROI,
`sqrt((box * pixel_size_x / 2)^2 + (box * pixel_size_y / 2)^2)`. The table ends at
`lateral_range` plus one pixel and is zero beyond it, so `fit` throws `ArgumentError`
for a larger ROI instead of fitting a truncated PSF. A SplinePSF is itself zero outside its
own lateral grid, so `lateral_range` plus one pixel must lie within that grid: by default the
model takes the largest `lateral_range` that does, and refuses a larger one. A 31 px box of
0.1 µm pixels has a half-diagonal of 2.19 µm, so it needs `lateral_range >= 2.19` and a
SplinePSF tabulated to at least ±2.29 µm (MicroscopePSFs' `SplinePSF(psf; lateral_range =
2.3, ...)`); a spline tabulated to ±1.5 µm covers boxes up to 19 px of 0.1 µm pixels. A plain
callable has no grid GaussMLE can check: its default `lateral_range` is 1.5 µm, and it must
describe the PSF out to `lateral_range` plus one pixel.

An emitter near the edge of its ROI, as at the edge of a sensor, is farther from the opposite
pixels than the half-diagonal, and pixels beyond the table are fitted as if the PSF were zero
there. Where the light lost that way can have shifted a fit by more than half its uncertainty, the
fit reports infinite uncertainties; a PSF that has died away at the end of its table loses nothing.
A `lateral_range` of `(box + 1) * pixel_size` reaches every position the default bounds allow.

A `PlanePSF` (MicroscopePSFs' plane focused `dz` away) of a SplinePSF keeps the spline's
grid, and its z range is the spline's shifted by `-dz`. One `SplinePSFModel` fits one PSF
in one ROI, so a `MultiChannelPSF` is refused: fit each channel with its own model, or fit
two channels at once with [`JointSplinePSFModel`](@ref) (below).

Construction builds a Float32 table of pixel averages, using composite two-point Gauss-Legendre
quadrature with five sub-intervals per lateral axis. The lateral table spacings are
`pixel_size_x / 5` and `pixel_size_y / 5`, extending to at least
`±(lateral_range + pixel_size_axis)` per axis; axial nodes span the inward-rounded
`z_range` with spacing at most 0.02 µm. A natural cubic B-spline interpolates these averages,
with zero second derivative at each axis endpoint. Fitting uses the table, with zero outside
its lateral range and z clamped to `z_range`. `fit` rebuilds the table and signal scale on
every call whose camera pixel size differs from the model's, about a second for a
PSFLearning-size table, so a chunked pipeline pays it per chunk: build the model at the
camera pixel size. An unchanged `(x, y)` pair reuses the model.

At fit time, Adapt transfers the coefficient table to the selected GPU and removes the
point callable from the kernel model. The table is shared across batches; a retry after
a GPU failure transfers it again to the selected device. POCL uses a device-array view
of the host table. No kernel calls the original point PSF or allocates a new table.
The Float32 coefficients occupy `4 * prod(size(model.pixel_psf.coefficients))` bytes,
typically about 5 to 10 MiB for a PSFLearning export, in addition to the ROI data.

Each pixel evaluation gathers 4 × 4 × 4 coefficients once and obtains the value and
analytic first derivatives from cubic B-spline basis weights. Each lateral derivative uses its own pixel size. Non-positive values
are clipped to zero with zero derivatives; axial derivatives are evaluated at clamped z.
The initial z scan uses a value-only gather from the same table.

The input must describe a point PSF: an already pixel-integrated callable would be integrated
twice. Tabulate slow callables, such as a vector PSF, as a `SplinePSF` before constructing the model.

N is the signal scale in photons for IdealCamera or electrons for sCMOS; background uses
the corresponding units per pixel. For a `MicroscopePSFs.AbstractPSF`, the point PSF is a
normalized photon density in µm^-2: N is total photons (or total electrons for sCMOS), and
the pixel averages are multiplied by the pixel area without renormalization. A stack used
to construct a `SplinePSF` must already have this density normalization. Construction throws
`ArgumentError` if the pixel-integrated sum over the `lateral_range` patch at the reference
plane lies outside `[0.5, 1.05]`, indicating an unnormalized density such as a raw bead image.

A plain callable has arbitrary scale and is normalized on the reference plane, so N is the
photons within the `lateral_range` patch at `z_ref` (electrons for sCMOS). Its energy must be
the same at every z for that signal interpretation to hold across z. The reference plane is
nearest z = 0 within the callable's valid range; for a `SplinePSF`, its own valid range is
used. Pixel-size rescaling preserves this plane and recomputes the appropriate scale.
A non-finite or non-positive reference sum for a plain callable throws `ArgumentError`.
Point samples are clipped at zero before quadrature for both conventions.

The scan start is the intensity centroid for x and y, the edge-pixel mean for the
background, the positive in-box sum above it for N, and the z of a Poisson likelihood scan
at those values (grid spacing at most 0.1 µm). One Levenberg-Marquardt fit reaches the
maximum of the basin it starts in, and the scan start is often in the wrong basin for a
defocused ROI. By default the fit therefore also starts from several fixed z values, as
SMAP's fitter does, and keeps the fit with the highest likelihood. The `starts` keyword
sets the number of starts before the end start described below (the scan start plus
`starts - 1` fixed ones). The default
is one fixed start per 0.4 µm over the central 80 % of `z_range`: 6 starts for ±1 µm, 5 for
±0.6 µm and 4 for ±0.5 µm. A single fixed start sits at the center of `z_range`; `m >= 2`
fixed starts sit at `center + 0.8 R (q / (m - 1) - 1/2)` for `q = 0 .. m - 1`, with `R`
the width of `z_range`. Each fixed start keeps the scan start's x, y, N and background, and
each start costs one more Levenberg-Marquardt fit with the full `iterations`.

With at least one fixed start, the fit may run once more: when the best fit so far lies
within `0.3 R` of an end of `z_range`, it also starts at that end. A fit usually stays on the side of
focus it starts on, and the fixed starts reach only to `0.1 R` from each end, so when a
calibration's focus lies near an end of its range, an emitter between the focus and that
end has no fixed start on its side; with a weakly astigmatic PSF, whose two sides of focus
look alike, its fit then often ends on the other side, which lies within `0.2 R` of the end.
On simulated pairs of ROIs of such a PSF, its focus 0.075 µm inside the end of a 1 µm range,
the joint fit ended more than 0.03 µm in z from a fit from 81 starts over the whole range for
up to 62 % of the emitters 0.015 to 0.055 µm from the end without this start, and for at most
11 of 300 with it, at 20,000 photons. At 2,000 photons it changes little (7 to 10 % of these
fits end at the other maximum with it, 10 to 16 % without): there the two sides of focus
differ by less than the margin below, the 81-start fit itself lies more than 0.03 µm from the
truth for most of these ROIs, and the noise decides the side of focus. Fits away from the
ends take no more time.

The end start's fit replaces the best one only when its log-likelihood is higher by more than
0.5, compared in the same single-precision arithmetic as every other start. Two maxima closer
than that are hardly told apart by the data: their likelihood ratio is below e^0.5 ≈ 1.65,
the drop in log-likelihood that bounds a 68 % likelihood interval of one parameter. The margin
matters because the end start begins on the bound of z: a fit that starts within its stop
tolerance of a maximum stops where it starts, and taken on a tie it would put an interior fit
on the bound, where it reports infinite uncertainties.

Each log-likelihood is a single-precision sum over the ROI's pixels, whose rounding grows
with the number of pixels, so the end start must also win by more than the largest error that
rounding can have: `(n - 1) u (|L1| + |L2|)` for `n` pixels (both images' for
`JointSplinePSFModel`), `u = 2^-24`, and `L1`, `L2` the two log-likelihoods in the deviance
form the fit climbs, each term at most 0 (wherever the count plus the read-noise variance is
at least 0). On simulated fits the difference of two starts'
log-likelihoods rounded by at most 0.002 on ROIs up to 21 x 21 pixels, where the bound is at
most 0.014, and by up to 0.06 at 51 x 51 (bound 0.43). At 129 x 129 it rounded by up to 1.9,
and without the bound an end start whose log-likelihood was 0.05 lower moved a fit 0.036 µm in
z. The bound, 13 to 17 there, keeps the earlier fit on such ROIs. A pixel whose count is
hundreds of times its expected count (a hot pixel) rounds by more on its own, about 1 for
18,000 counts on an expected 20, in a fit its p-value rejects. On six simulated calibrations, 20,000 one-image fits, a margin
of 0.5 missed the highest maximum by more than 0.5 as often as a comparison in double
precision down to 1e-4 (73 fits, against 158 with the fixed starts alone and 108 with a margin
of 1) and put fewer fits on the z bound (221 against 257).

That higher maximum is not always nearer the truth, and at low counts it is often on the bound
itself. On one image of the same PSF and range, 9 x 9 ROIs, background 20, 300 emitters at
each of z = -0.06, 0, 0.02, 0.04 and 0.06 µm from focus, the end start brought 265 more of the
1,500 fits within 0.03 µm of the truth at 20,000 photons, with 15 more on the z bound; at 5,000
photons 54 more within 0.03 µm and 75 more on the bound; at 2,000 photons 11 more and 61 more.
Emitters on the far side of focus lose a few: at z = -0.06 µm, 103 of 300 fits ended within
0.03 µm of the truth at 2,000 photons with the end start and 109 without, 196 and 212 at 5,000,
296 and 297 at 20,000. Each changed fit is the one the data favor (the higher likelihood); a
fit on the bound reports infinite uncertainties, so filtering on finite uncertainties removes
it.

`starts = 1` fits from the scan start alone, which can settle in a wrong z basin of a
defocused ROI: on simulated 15 px ROIs of an aberrated vector PSF focused 0.6 µm above the
coverslip, with emitters 0.4 to 0.5 µm from focus, one start ended more than 0.05 below the
best log-likelihood found in 96 of 1,000 fits on the side of focus away from the coverslip
and in none of 1,000 on the other side, and the default in none. The fit is
Levenberg-Marquardt on the full Fisher matrix, climbing the Poisson likelihood (IdealCamera) or the Poisson-shifted
likelihood `(d + v) log(μ + v) - (μ + v)` with `v` the read-noise variance (sCMOS). The
default constraints cap x and y steps at 1 pixel and z steps at 0.05 µm; photon and
background steps are not capped (photons ≥ 1, background ≥ 0.01). A parameter on a bound
whose gradient points out of the box is held there while the others take their step.
Each start stops once converged, as the Gaussian fits do, and the fit counts as converged
when the start it keeps did. `iterations` caps the Levenberg-Marquardt pixel passes of each
start: the last pass only evaluates, so a start takes at most `iterations - 1` steps and
`iterations = 1` returns it. A PSF with no z information at some plane (one symmetric in z
about focus, such as an unaberrated PSF at z = 0) leaves z undetermined there: about half of
such fits never meet the stop test and run to the cap, though x, y, N and the background
still reach their CRLB. The p-value is the Pearson statistic
(d - μ)²/(μ + v), as for every model. `fit` on a bare `Array` uses this model's own `pixel_size`, not the 0.1 µm
of the Gaussian models.

**Use this model when:**
- You have a calibrated PSF that a Gaussian does not describe well
- You need z-position information from that PSF

### JointSplinePSFModel - One Emitter in Two Images

One emitter seen in two images of the same frame, such as the two polarization channels
behind a polarizing beam splitter or two focal planes, fitted to both images at once:
shared x, y, z and total photons, one background per image (6 parameters). The model is
built from a two-channel MicroscopePSFs `MultiChannelPSF`, such as the one PSFLearning
exports for a multi-channel setup, and fits its forward law: image `v` records
`N * transmission[v]` photons of channel `v`'s PSF, at the position its registration maps
the emitter to and at `z + z_offset[v]`. The registration (an affine `[A t]` from the
reference camera's microns to channel `v`'s), the transmissions (the photon split between
the images, learned with the PSF) and the z offsets are held fixed. Each channel must be a
3D `SplinePSF` (or a `PlanePSF` of one) that integrates to one at every z; a 4Pi channel,
normalized only on average over its fringe, is not supported.

```julia
using GaussMLE, MicroscopePSFs

mc = load_psf("hv.h5")                            # a two-channel MultiChannelPSF
model = JointSplinePSFModel(mc; pixel_size = 0.1)
smld, info = fit((batch_ref, batch_other); psf_model = model)
smld.emitters[1].bg2                              # the second image's background
```

The two `ROIBatch`es hold the same emitters in the same order and frames, the first from
the reference channel (`mc.reference`, which need not be channel 1); each batch's corners
place its ROIs on its own camera, which may be the same camera object (two halves of one
sensor) or two crops. Each camera's pixel size and calibration apply to its own image, and
any registration with an invertible linear part works, mirrored and rotated ones included
(one close to singular, `|det|` below `1e-6` times its largest entry squared, is refused).
The reference channel's registration must be exactly the identity: MicroscopePSFs accepts
one within rounding of it, and that is refused here, because positions are reported on the
reference camera. Positions come back in the reference camera's microns, in
`Emitter3DFitJoint`: the fields of `Emitter3DFitGaussMLE`, with `photons` the total over
both images before transmission and `bg` the reference image's background, then `bg2` and
`σ_bg2`.

The corners are part of the fit, not only of the output: with the registration they say
where the emitter of the first ROI lies in the second. Each ROI must contain its emitter's
position in its image; that is the caller's to ensure, and `fit` checks only that the two
ROIs of a pair overlap. A pair with wrong corners is a wrong fit, and beyond that
requirement its corners alone cannot show it.

`fit` refuses, with an `ArgumentError`:

- a ROI that does not lie on its camera (for an `IdealCamera` too);
- a pair whose first ROI the registration maps entirely outside its second ROI, so that no
  position is in both;
- a camera whose pixel edges are not evenly spaced, and counts that are not finite after the
  camera calibration. (A pixel marked dead in the gain map or the `qe` map is left out of the fit.)

`fit` warns, and fits every pair as given, when second ROIs are farther from where the
registration puts the first ones than two ROIs each placed on the pixel that holds the
emitter can be: one first-camera pixel mapped to the second camera plus one second-camera
pixel, per axis, between the mapped centre of the first ROI and the centre of the second.
The warning comes when the median over at least 5 pairs is beyond that, or single pairs are
beyond 1.5 times that. Pairs with a ROI at a sensor edge are not counted: a box finder
moves such a ROI inward of its emitter. A registration that does not match the cameras,
swapped batches and a crop with the wrong origin give this warning when they are not
refused and move the ROIs beyond that limit; a smaller error, such as a crop origin one
pixel off, can give none, so silence is not a confirmation. Valid pairs placed another way give the warning too, for example ROIs
centred on the brightest pixel of a PSF whose peak is off its emitter, which is why it is a
warning.

Every pair's offset is in the result, as `smld.metadata["pair_offsets_px"]`: a 2 × n
matrix, x and y in second-camera pixels, of the centre of the first ROI mapped to the
second camera minus the centre of the second ROI. A caller who knows how the ROIs were
placed can filter on it with a limit of its own.

A fit reports infinite uncertainties, as a fit on a position bound does, when its emitter
ends so near the edge of a ROI, in an image that receives light, that the image's table ends
inside that ROI (at `lateral_range` plus about one pixel) and the light lost beyond it can have
shifted the fit by more than half its uncertainty. For a broad PSF in a box as wide as the table
reaches, this includes an emitter in the outermost pixels of a sensor.

An image with zero transmission holds no light of the emitter. Its table need not reach the
box, and its ROI is not judged for a cut-off PSF. If it is the second image, its ROI may lie
anywhere on its camera, and the pair is neither refused nor warned about. The reference ROI
is judged whatever its transmission, because the fitted position is expressed in its pixels
and bounded near its box (the default bounds reach about a pixel beyond it).

With `starts = 1` the fit relies on the z scan of its start alone. Where two z, one on each
side of focus, fit the start almost equally well, the scan can take the wrong one and the
fit then converges there; the default starts are there for that.

A second ROI that is a pixel or two from where it should be is fitted with finite
uncertainties and a wrong position, and neither filter is sure to catch it. The p-value
shows a large error of this kind, but at a few hundred photons most fits with a one-pixel
error pass `p > 0.05`. The pairing is the caller's to get right; the simplest way is to
find ROIs in the reference image and place the second ROI through the registration.

A camera that is a crop of a sensor must carry the crop's pixel edges
(`IdealCamera(edges_x, edges_y)`); a camera built from a pixel range starts at 0 whatever
the range's first pixel. When a camera's pixel size differs from the model's `pixel_size`,
that image's table is integrated again on every `fit` call, as `SplinePSFModel`'s is.

Each image gets `SplinePSFModel`'s checks (its channel's grid must cover `lateral_range`
plus one pixel, its table must cover the z range shifted by its offset), and the fit is
`SplinePSFModel`'s: the same likelihood summed over both images, the same
Levenberg-Marquardt fit on the full (here 6 × 6) Fisher matrix and stop test, and the same
z starts. The start uses both images: each image's edge background, the two centroids
weighted by transmission times signal (an image with zero transmission sets only its own
background), and a z scan of the Poisson likelihood of both images, for sCMOS pairs too
(as `SplinePSFModel`'s scan; the fit then climbs the sCMOS likelihood). The CRLB
is the inverse Fisher matrix over both images, so it reflects all the information they
carry together: on simulated pairs of an astigmatic PSF with the second image focused
0.15 µm deeper, the joint fit's x uncertainty was below either image's alone, and fits
scatter at their CRLB. The p-value is the Pearson statistic over both images' pixels,
`2 * box^2 - 6` degrees of freedom (one more for each parameter held fixed). On simulated 9 px pairs a joint fit took about 1.5 times
as long as a `SplinePSFModel` fit of one image on the CPU (16 threads). On a GPU
it takes 2 to 4 times as long (see the speed table in the package's README).
`JointSplinePSFModel` needs MicroscopePSFs 0.5.7 or later.

**Use this model when:**
- Every emitter appears in two images (channels, planes or polarizations) with a known
  registration and photon split
- You want one localization and one CRLB from both images, rather than two fits to merge

## Custom PSF Models

A subtype of `GaussMLE.PSFModel` defined outside this package must be `isbits` after
`Adapt.adapt_structure` to run on GPUs and on the CPU backend of KernelAbstractions 0.10
(POCL), which a fresh environment resolves: the kernel receives every model through Adapt.
The CPU backend of KernelAbstractions 0.9 does not require it. Hold numbers, `SVector`s and
arrays that Adapt moves to the device, and drop host-only fields (a callable, a heap array)
in `adapt_structure`, as `SplinePSFModel` does with its point PSF. `simple_initialize` must
return an `SVector`, as `SplinePSFModel`'s does, not an `MVector`. Otherwise the fit fails
with a `GPUCompiler.KernelError` ("passing non-bitstype argument").

A model `MyModel <: GaussMLE.PSFModel{N, Float32}` with `N` parameters, the first two x and y in ROI
pixels, needs five methods:

- `GaussMLE.to_pixel_units(psf, pixel_size)`: the model with its widths in pixels. For a camera
  whose pixels are not square, define `GaussMLE.to_pixel_units(psf, pixel_size_x, pixel_size_y)`
  as well; without it such a camera is refused.
- `GaussMLE.simple_initialize(roi, box_size, psf)`: the start of the fit, an `SVector{N, Float32}`.
- `GaussMLE.default_constraints(psf, box_size)`: a `GaussMLE.ParameterConstraints{N}(lower, upper,
  max_step)`, the bounds and step limits used when the caller gives none.
- `GaussMLE.compute_pixel_derivatives(i, j, θ, psf)`: the expected count of the pixel in row `i` and
  column `j`, and its `N` first derivatives as an `SVector`.
- `GaussMLE.to_emitter(psf, result, idx, camera; dataset, track_id, id)`: the emitter of fit `idx`,
  with positions in microns. A model with the parameters of a built-in one can pass its arguments
  on to that model's method.

Three optional methods give the roles of a model's parameters. All are internal names, and
without them a model is treated as 2D, a negative lower bound on the photons or the background is
accepted and a width bound is not marked:

- `GaussMLE._has_axial_position(::Type{<:MyModel}) = true` when parameter 3 is z (the
  x, y, z, N, bg order of `AstigmaticXYZNB` and `SplinePSFModel`). The fit then reports the
  x-z and y-z covariances, and a fit whose z ends on a bound gets infinite uncertainties,
  as one on an x or y bound does. Without it those covariances are zero and a z bound is
  not marked.
- `GaussMLE._photon_background_indices(::MyModel) = (4, 5)`, the positions of the photon
  count and the background. The fit then refuses a negative lower bound on either with an
  `ArgumentError`. Without it a negative one is accepted; where the expected count plus the
  read-noise variance is negative, the objective is minus infinity, so a fit stays defined. A fit
  whose photon count ends on a bound then also gets infinite uncertainties.
  Bounds in reverse order or NaN, and step limits that are not positive, are refused for every
  model.
- `GaussMLE._width_indices(::MyModel) = (5,)`, the positions of fitted PSF widths. A fit with
  one of them on a bound then gets infinite uncertainties.

## Model Comparison

| Feature | GaussianXYNB | GaussianXYNBS | GaussianXYNBSXSY | AstigmaticXYZNB | SplinePSFModel | JointSplinePSFModel |
|---------|--------------|---------------|------------------|-----------------|----------------|---------------------|
| Parameters | 4 | 5 | 6 | 5 | 5 | 6 |
| PSF sigma | Fixed | Fitted | Fitted (x,y) | Calibrated | Tabulated shape | Tabulated, per image |
| Dimensions | 2D | 2D | 2D | 3D | 3D | 3D, two images |
| Backend | CPU/GPU | CPU/GPU | CPU/GPU | CPU/GPU | CPU/GPU | CPU/GPU |

The README has a table of fits per second for each model on a CPU and a GPU.

## Unit Convention

**Spatial PSF calibration parameters use physical units (microns):**

- `GaussianXYNB(sigma)`: sigma in microns (e.g., `0.13f0` = 130nm)
- `AstigmaticXYZNB`: sigma_x0, sigma_y0, gamma, d all in microns
- `AstigmaticXYZNB`: Ax, Ay, Bx and By are dimensionless
- `SplinePSFModel`: callable coordinates, z range, and pixel size are in microns

Internally, x, y and lateral widths use pixels based on the camera pixel size; z for both 3D models, and astigmatic gamma and d, remain in microns.

## Choosing the Right Model

### Decision Tree

1. **Do you need 3D localization?**
   - Yes, with an astigmatism calibration -> Use `AstigmaticXYZNB`
   - Yes, with a tabulated or learned PSF -> Use `SplinePSFModel`
   - No -> Continue to step 2

2. **Is your PSF well-characterized and stable?**
   - Yes -> Use `GaussianXYNB`
   - No -> Continue to step 3

3. **Is your PSF isotropic (circular)?**
   - Yes -> Use `GaussianXYNBS`
   - No -> Use `GaussianXYNBSXSY`

### Performance Considerations

**GaussianXYNB advantages:**
- Fewer parameters to estimate
- Faster on a CPU (README, Performance); on a GPU the three 2D models take about the same time

**Variable-sigma model advantages:**
- Adapts to PSF variations
- Can detect PSF changes
- More accurate when PSF is variable
- Provides PSF width measurements for quality control

## Practical Examples

### Example 1: Standard SMLM with Fixed PSF

```julia
using GaussMLE
using Statistics

# Known PSF width from calibration (130nm)
psf = GaussianXYNB(0.13f0)

# Create fitter
fitter = GaussMLEConfig(psf_model = psf)

# Fit data
smld, info = fit(batch, fitter)

# Extract results
x_positions = [e.x for e in smld.emitters]
precisions = [e.σ_x for e in smld.emitters]

println("Mean precision: $(mean(precisions) * 1000) nm")
```

### Example 2: Variable PSF for Quality Control

```julia
using GaussMLE
using Statistics

# Variable sigma model
psf = GaussianXYNBS()

fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)

# Analyze PSF width distribution
sigmas = [e.σ for e in smld.emitters]
println("Mean PSF width: $(mean(sigmas)) microns")
println("PSF width std: $(std(sigmas)) microns")

# Filter by PSF width
valid = filter(e -> 0.1 < e.σ < 0.2, smld.emitters)
println("Valid localizations: $(length(valid)) / $(length(smld.emitters))")
```

### Example 3: 3D Astigmatic Localization

```julia
using GaussMLE
using Statistics

# Astigmatic PSF from calibration
psf = AstigmaticXYZNB{Float32}(
    0.13f0, 0.13f0,  # sigma_x0, sigma_y0
    0.05f0, 0.05f0,  # Ax, Ay
    0.3f0, 0.3f0,    # Bx, By
    0.05f0,          # gamma
    0.4f0            # d: depth scale
)

fitter = GaussMLEConfig(psf_model = psf)
smld, info = fit(batch, fitter)

# Extract 3D positions
x = [e.x for e in smld.emitters]
y = [e.y for e in smld.emitters]
z = [e.z for e in smld.emitters]

println("Z range: $(extrema(z)) microns")
println("Mean Z precision: $(mean([e.σ_z for e in smld.emitters]) * 1000) nm")
```

## Mathematical Formulation

The four Gaussian models use the Gaussian expectation with pixel integration:

```math
\mu_{i,j}(\theta) = \theta_{bg} + \theta_N \int_{i-0.5}^{i+0.5} \int_{j-0.5}^{j+0.5}
\frac{1}{2\pi \sigma_x \sigma_y} \exp\left(-\frac{(x-\theta_x)^2}{2\sigma_x^2} - \frac{(y-\theta_y)^2}{2\sigma_y^2}\right) dx \, dy
```

Where:
- For **GaussianXYNB**: sigma_x = sigma_y = sigma (fixed)
- For **GaussianXYNBS**: sigma_x = sigma_y = sigma (fitted)
- For **GaussianXYNBSXSY**: sigma_x, sigma_y (independently fitted)
- For **AstigmaticXYZNB**: sigma_x(z), sigma_y(z) from calibration curve

For `SplinePSFModel`, let `f` be the point PSF in micron coordinates and pₓ, pᵧ the camera pixel sizes.
The table interpolates the pixel average:

```math
A_{p_x,p_y}(d_x,d_y,z) = \frac{1}{p_x p_y}
\int_{d_y-p_y/2}^{d_y+p_y/2} \int_{d_x-p_x/2}^{d_x+p_x/2}
\max(0, f(u,v,z))\,du\,dv.
```

With `table` the natural cubic interpolant of these averages, the expected count is:

```julia
μ = bg + N * px_scale * max(0, table((j-x)*p_x, (i-y)*p_y, clamp(z, z_range...)))
```

For a `MicroscopePSFs.AbstractPSF` photon density, `px_scale = p_x * p_y`, so the signal is N times
the pixel integral. For a plain callable, `px_scale` is the reciprocal sum of pixel averages
on the reference patch at `z_ref`, so N counts the photons in that patch on the reference
plane. The final clipping removes negative interpolation overshoot.

## Model Validation

### Checking Fit Quality

```julia
# All emitters have goodness-of-fit p-value
pvalues = [e.pvalue for e in smld.emitters]

# Share of fits the model does not describe at the 1 % level: about 0.01 when it is right
println("p < 0.01: $(count(<(0.01), pvalues) / length(pvalues))")
```

The p-value tests the PSF model as well as the fit. A real spot is not exactly Gaussian, so the
brighter it is, the smaller its p-value, even where x, y and their uncertainties are right. Of
simulated diffraction spots in focus (1.4 NA, 670 nm, background 10 per pixel), fitted with
`GaussianXYNB` at the width that fits them best, a cut at 0.01 drops 4 % at 1,000 photons, 31 % at
2,000 and all at 5,000, although their positions scatter as `σ_x` says. Plot the p-value against
photons before you cut on it, and prefer cuts on `σ_x`, `photons` and, for `GaussianXYNBS`, the
fitted width. With the background held fixed at 1 photon per pixel or less, a cut at 0.01 drops
2 to 20 % of correct fits (see [Goodness of Fit](@ref)).

Because a real spot is not exactly Gaussian, `photons` is the signal of the fitted Gaussian: for
these spots 17 % less than their own, and 29 % less at 0.2 μm from focus.

### Comparing Models

```julia
using GaussMLE
using Statistics

# Fit with both models
fitter_fixed = GaussMLEConfig(psf_model = GaussianXYNB(0.13f0))
fitter_var = GaussMLEConfig(psf_model = GaussianXYNBS())

smld_fixed, info_fixed = fit(batch, fitter_fixed)
smld_var, info_var = fit(batch, fitter_var)

# Compare position estimates
x_fixed = [e.x for e in smld_fixed.emitters]
x_var = [e.x for e in smld_var.emitters]

println("Position RMS difference: $(sqrt(mean((x_fixed .- x_var).^2)) * 1000) nm")
```
