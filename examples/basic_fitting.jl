"""
Basic GaussMLE fitting example
Demonstrates the simplest workflow: fit Gaussian blobs with default settings
"""

# Run from the repository root: julia --project examples/basic_fitting.jl

using GaussMLE
using SMLMData
using Statistics

println("=== Basic Fitting Example ===\n")

# Simulate 100 ROIs of 11×11 pixels, one spot of 130 nm width in each
println("Generating synthetic data...")
camera = IdealCamera(64, 64, 0.1)  # 100 nm pixels
batch = generate_roi_batch(camera, GaussianXYNB(0.13f0); n_rois = 100, roi_size = 11)

# Create fitter with defaults
println("Creating fitter with default settings...")
fitter = GaussMLEConfig()

# Fit. The batch holds each ROI's place on the camera, so positions are on the camera.
# (fit(batch.data, fitter), an array alone, gives positions within each ROI.)
println("Fitting $(length(batch)) ROIs...")
smld, info = fit(batch, fitter)

# Display results
println("\n=== Results ===")
println("Type: $(typeof(smld).name.name)")
println("Fitted: $(length(smld.emitters)) localizations")

# Extract statistics
x_positions = [e.x for e in smld.emitters]
y_positions = [e.y for e in smld.emitters]
photons = [e.photons for e in smld.emitters]
backgrounds = [e.bg for e in smld.emitters]
precisions_x = [e.σ_x for e in smld.emitters]

println("Positions on the camera: x $(round.(extrema(x_positions), digits = 2)), \
    y $(round.(extrema(y_positions), digits = 2)) μm")
println("Mean photons: $(round(mean(photons), digits = 1)) ± \
    $(round(mean([e.σ_photons for e in smld.emitters]), digits = 1))")
println("Mean background: $(round(mean(backgrounds), digits = 1)) ± \
    $(round(mean([e.σ_bg for e in smld.emitters]), digits = 1))")
println("Mean precision: $(round(mean(precisions_x) * 1000, digits = 1)) nm")

println("\n✓ Basic fitting complete!")
println("\nThe output is a BasicSMLD: positions in microns on the camera, with the frame \
    of each ROI (here all 1).")
