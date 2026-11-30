# les_diagnostics.jl — the LES's energy, mixing and vorticity diagnostics,
# from Oceanostics (github.com/tomchor/Oceanostics, 0.21), the package Chor &
# Wenegrat (2025) computed theirs with. Thin wrappers, so les_diamond_real.jl
# and the test (tools/test_les_diagnostics.jl) name them one way.
#
# History: 2026-11-30 these were copies of Oceanostics 0.21.7's kernels,
# because Oceanostics needs Julia 1.12 for Oceananigans 0.118 and NCAR's
# module was 1.11. With Julia 1.12 from juliaup the package itself is back in
# the project; the rotation-pair LES runs (LES2p_DS_summer_S0_f2_cyc/_acyc)
# used the copies, which were the same code.
#
#   KineticEnergyDissipationRate(model)     εₖ = 2ν SᵢⱼSᵢⱼ                (C, C, C)
#       KineticEnergyEquation.KineticEnergyIsotropicDissipationRate, ν the
#       closure's (dynamic-Smagorinsky eddy) viscosity: Chor & Wenegrat's εₖ.
#   BuoyancyVarianceDissipationRate(model)  χ = -2 ∂ⱼb ⋅ qⱼ               (C, C, C)
#       TracerVarianceDissipationRate(model, :b), q the closure's diffusive
#       buoyancy flux (= 2κ|∇b|² for a Fickian closure). Their buoyancy
#       mixing rate (Eq. 10) is εₚ = χ / (2 N∞²): divide in post-processing.
#   ErtelPotentialVorticity(model)          q = (f ẑ + ∇×u) ⋅ ∇b         (F, F, F)
#       Their Fig. 5 shows q / (N∞² f), filtered at 15 m (Oceanostics'
#       BoxFilter / GaussianFilter).
#   RossbyNumber(model)                     Ro = ζ / f                     (F, F, F)
#       Cyclonic vorticity is Ro > 0 whatever the sign of f.

import Oceanostics

KineticEnergyDissipationRate(model) = Oceanostics.KineticEnergyEquation.KineticEnergyIsotropicDissipationRate(model)
BuoyancyVarianceDissipationRate(model; tracer_name = :b) = Oceanostics.TracerVarianceDissipationRate(model, tracer_name)
ErtelPotentialVorticity(model; tracer_name = :b) = Oceanostics.ErtelPotentialVorticity(model; tracer_name)
RossbyNumber(model) = Oceanostics.RossbyNumber(model)
