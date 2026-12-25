"""
3D Astigmatic Localization Example
Demonstrates 3D fitting with astigmatic PSF model
"""

# Run from the repository root: julia --project examples/astigmatic_3d.jl

using GaussMLE
using SMLMData
using Statistics

println("=== 3D Astigmatic Localization Example ===\n")

# Create astigmatic PSF model
println("Creating astigmatic PSF model...")
psf_3d = AstigmaticXYZNB{Float32}(
    0.13f0, 0.13f0,  # σx₀, σy₀ (microns) at focus
    0.05f0, 0.05f0,  # Ax, Ay
    0.3f0, 0.3f0,    # Bx, By
    0.05f0,          # γ (focal offset, microns)
    0.4f0            # d (depth scale, microns)
)
println("  PSF: Astigmatic 3D")

# Generate data
println("\nGenerating synthetic 3D data...")
camera = IdealCamera(64, 64, 0.1)  # 100 nm pixels
data = generate_roi_batch(camera, psf_3d; n_rois = 50, roi_size = 13).data

# Create fitter
println("\nCreating 3D fitter...")
fitter = GaussMLEConfig(psf_model = psf_3d)

# Fit
println("Fitting $(size(data, 3)) ROIs...")
smld, info = fit(data, fitter)

# Extract results
println("\n=== Results ===")
println("Fitted: $(length(smld.emitters)) 3D localizations")

x_pos = [e.x for e in smld.emitters]
y_pos = [e.y for e in smld.emitters]
photons = [e.photons for e in smld.emitters]
z_pos = [e.z for e in smld.emitters]
σ_x = [e.σ_x for e in smld.emitters]
σ_y = [e.σ_y for e in smld.emitters]
σ_z = [e.σ_z for e in smld.emitters]

println("\nPositions (x and y within each ROI, z from focus):")
println("  x: mean $(round(mean(x_pos), digits = 2)) μm, \
    uncertainty $(round(median(σ_x) * 1000, digits = 1)) nm")
println("  y: mean $(round(mean(y_pos), digits = 2)) μm, \
    uncertainty $(round(median(σ_y) * 1000, digits = 1)) nm")
println("  z: $(round(minimum(z_pos), digits = 2)) to $(round(maximum(z_pos), digits = 2)) μm, \
    uncertainty $(round(median(σ_z) * 1000, digits = 1)) nm")

println("\nPhotometry:")
println("  Mean photons: $(round(mean(photons), digits = 1))")

println("\n✓ 3D astigmatic fitting complete!")
println("Output: BasicSMLD ready for ecosystem")
