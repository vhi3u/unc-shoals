# les_diagnostics.jl — the LES's energy, mixing and vorticity diagnostics,
# ported from Oceanostics (github.com/tomchor/Oceanostics, v0.21.7), the
# package Chor & Wenegrat (2025) computed theirs with.
#
# Why a port: every Oceanostics release that supports Oceananigans 0.118
# needs Julia 1.12 (see flow_over_shoals_sweep.jl), and Casper/Derecho run
# 1.11. The kernels below are Oceanostics' own, unchanged but for the closure
# fields being passed in explicitly; each names the Oceanostics function it
# copies. Oceananigans 0.118 has the same `model.closure_fields` and
# `νᶜᶜᶜ(i, j, k, grid, closure, K, clock, fields)` they were written against.
#
#   KineticEnergyDissipationRate(model)     εₖ = 2ν SᵢⱼSᵢⱼ                (C, C, C)
#       Oceanostics.KineticEnergyEquation.KineticEnergyIsotropicDissipationRate,
#       ν the closure's (here the dynamic-Smagorinsky eddy) viscosity: Chor &
#       Wenegrat's Eq. for εₖ, "ν the subgrid-scale viscosity".
#   BuoyancyVarianceDissipationRate(model)  χ = -2 ∂ⱼb ⋅ qⱼ               (C, C, C)
#       Oceanostics.TracerVarianceEquation.TracerVarianceDissipationRate for
#       b, q the closure's diffusive buoyancy flux; = 2κ|∇b|² for a Fickian
#       closure. Their buoyancy mixing rate (Eq. 10) is εₚ = κ|∇b|²/N∞² =
#       χ / (2 N∞²): divide in post-processing.
#   ErtelPotentialVorticity(model)          q = (f ẑ + ∇×u) ⋅ ∇b         (F, F, F)
#       Oceanostics.FlowDiagnostics.ErtelPotentialVorticity, all three
#       components; their Fig. 5 shows q / (N∞² f), filtered at 15 m.
#   RossbyNumber(model)                     Ro = ω ⋅ f / |f|²  = ζ / f   (F, F, F)
#       Oceanostics.FlowDiagnostics.RossbyNumber on an FPlane: cyclonic
#       vorticity is Ro > 0 whatever the sign of f.

using Oceananigans.Operators
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans: fields
using Oceananigans.TurbulenceClosures: νᶜᶜᶜ, diffusive_flux_x, diffusive_flux_y, diffusive_flux_z

# ── εₖ: Oceanostics KineticEnergyIsotropicDissipationRate ─────────────────
@inline fψ_plus_gφ²(i, j, k, grid, f, ψ, g, φ) = (f(i, j, k, grid, ψ) + g(i, j, k, grid, φ))^2

@inline function isotropic_viscous_dissipation_rate_ccc(i, j, k, grid, u, v, w, p)
    Σˣˣ² = ∂xᶜᶜᶜ(i, j, k, grid, u)^2
    Σʸʸ² = ∂yᶜᶜᶜ(i, j, k, grid, v)^2
    Σᶻᶻ² = ∂zᶜᶜᶜ(i, j, k, grid, w)^2

    Σˣʸ² = ℑxyᶜᶜᵃ(i, j, k, grid, fψ_plus_gφ², ∂yᶠᶠᶜ, u, ∂xᶠᶠᶜ, v) / 4
    Σˣᶻ² = ℑxzᶜᵃᶜ(i, j, k, grid, fψ_plus_gφ², ∂zᶠᶜᶠ, u, ∂xᶠᶜᶠ, w) / 4
    Σʸᶻ² = ℑyzᵃᶜᶜ(i, j, k, grid, fψ_plus_gφ², ∂zᶜᶠᶠ, v, ∂yᶜᶠᶠ, w) / 4

    ν = νᶜᶜᶜ(i, j, k, grid, p.closure, p.closure_fields, p.clock, p.model_fields)

    return 2ν * (Σˣˣ² + Σʸʸ² + Σᶻᶻ² + 2 * (Σˣʸ² + Σˣᶻ² + Σʸᶻ²))
end

function KineticEnergyDissipationRate(model)
    u, v, w = model.velocities
    p = (; model.closure, model.closure_fields, model.clock, model_fields = fields(model))
    return KernelFunctionOperation{Center, Center, Center}(isotropic_viscous_dissipation_rate_ccc, model.grid, u, v, w, p)
end

# ── χ: Oceanostics TracerVarianceDissipationRate ──────────────────────────
@inline Axᶠᶜᶜ_δcᶠᶜᶜ_q₁ᶠᶜᶜ(i, j, k, grid, closure, closure_fields, id, c, args...) =
    - Axᶠᶜᶜ(i, j, k, grid) * δxᶠᵃᵃ(i, j, k, grid, c) * diffusive_flux_x(i, j, k, grid, closure, closure_fields, id, c, args...)
@inline Ayᶜᶠᶜ_δcᶜᶠᶜ_q₂ᶜᶠᶜ(i, j, k, grid, closure, closure_fields, id, c, args...) =
    - Ayᶜᶠᶜ(i, j, k, grid) * δyᵃᶠᵃ(i, j, k, grid, c) * diffusive_flux_y(i, j, k, grid, closure, closure_fields, id, c, args...)
@inline Azᶜᶜᶠ_δcᶜᶜᶠ_q₃ᶜᶜᶠ(i, j, k, grid, closure, closure_fields, id, c, args...) =
    - Azᶜᶜᶠ(i, j, k, grid) * δzᵃᵃᶠ(i, j, k, grid, c) * diffusive_flux_z(i, j, k, grid, closure, closure_fields, id, c, args...)

@inline tracer_variance_dissipation_rate_ccc(i, j, k, grid, args...) =
    2 * (ℑxᶜᵃᵃ(i, j, k, grid, Axᶠᶜᶜ_δcᶠᶜᶜ_q₁ᶠᶜᶜ, args...) +
         ℑyᵃᶜᵃ(i, j, k, grid, Ayᶜᶠᶜ_δcᶜᶠᶜ_q₂ᶜᶠᶜ, args...) +
         ℑzᵃᵃᶜ(i, j, k, grid, Azᶜᶜᶠ_δcᶜᶜᶠ_q₃ᶜᶜᶠ, args...)) / Vᶜᶜᶜ(i, j, k, grid)

function BuoyancyVarianceDissipationRate(model; tracer_name = :b)
    id = findfirst(n -> n === tracer_name, propertynames(model.tracers))
    return KernelFunctionOperation{Center, Center, Center}(tracer_variance_dissipation_rate_ccc, model.grid,
        model.closure, model.closure_fields, Val(id), model.tracers[tracer_name],
        model.clock, fields(model), model.buoyancy)
end

# ── q: Oceanostics ErtelPotentialVorticity ────────────────────────────────
@inline function ertel_potential_vorticity_fff(i, j, k, grid, u, v, w, b, fx, fy, fz)
    dWdy =  ℑxᶠᵃᵃ(i, j, k, grid, ∂yᶜᶠᶠ, w)
    dVdz =  ℑxᶠᵃᵃ(i, j, k, grid, ∂zᶜᶠᶠ, v)
    dbdx = ℑyzᵃᶠᶠ(i, j, k, grid, ∂xᶠᶜᶜ, b)
    pv_x = (fx + dWdy - dVdz) * dbdx

    dUdz =  ℑyᵃᶠᵃ(i, j, k, grid, ∂zᶠᶜᶠ, u)
    dWdx =  ℑyᵃᶠᵃ(i, j, k, grid, ∂xᶠᶜᶠ, w)
    dbdy = ℑxzᶠᵃᶠ(i, j, k, grid, ∂yᶜᶠᶜ, b)
    pv_y = (fy + dUdz - dWdx) * dbdy

    dVdx =  ℑzᵃᵃᶠ(i, j, k, grid, ∂xᶠᶠᶜ, v)
    dUdy =  ℑzᵃᵃᶠ(i, j, k, grid, ∂yᶠᶠᶜ, u)
    dbdz = ℑxyᶠᶠᵃ(i, j, k, grid, ∂zᶜᶜᶠ, b)
    pv_z = (fz + dVdx - dUdy) * dbdz

    return pv_x + pv_y + pv_z
end

function ErtelPotentialVorticity(model; tracer_name = :b)
    u, v, w = model.velocities
    return KernelFunctionOperation{Face, Face, Face}(ertel_potential_vorticity_fff, model.grid,
        u, v, w, model.tracers[tracer_name], 0, 0, model.coriolis.f)
end

# ── Ro: Oceanostics RossbyNumber (FPlane, no background flow) ─────────────
@inline function rossby_number_fff(i, j, k, grid, u, v, w, f)
    dvdx = ℑzᵃᵃᶠ(i, j, k, grid, ∂xᶠᶠᶜ, v)
    dudy = ℑzᵃᵃᶠ(i, j, k, grid, ∂yᶠᶠᶜ, u)
    return (dvdx - dudy) / f
end

function RossbyNumber(model)
    u, v, w = model.velocities
    return KernelFunctionOperation{Face, Face, Face}(rossby_number_fff, model.grid, u, v, w, model.coriolis.f)
end
