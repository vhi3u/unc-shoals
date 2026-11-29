# julia --project=. tools/test_front_thermal_wind.jl
#
# Checks src/front_profile.jl, the cross-shelf front and its thermal-wind
# inflow (SWEEP_FRONT_DT / SWEEP_FRONT_DS / SWEEP_FRONT_TW), without running
# the model:
#   1. thermal-wind balance: f ∂v_tw/∂z against ∂b/∂x, with b computed from
#      the model's own equations of state (linear and TEOS-10) on T and S
#      fields that carry the front, by finite differences
#   2. the closed-form column transport V_tw against quadrature of v_tw
#   3. surface geostrophy: g ∂η_tw/∂x = f v_tw(x, 0)
#   4. signs: warm offshore → northward shear; fresh inshore → southward
#   5. regression: the salinity front equals the formula every earlier
#      front run used
using Test
using Printf
using SeawaterPolynomials
using SeawaterPolynomials.TEOS10
using Oceananigans: SeawaterBuoyancy
using Oceananigans.BuoyancyFormulations: LinearEquationOfState

include(joinpath(@__DIR__, "..", "src", "front_profile.jl"))

const g = 9.80665
const f = 2 * 7.292115e-5 * sind(35.2480)
const ρ₀ = 1024.0
# Diamond cape front: on the shelf break, surface-trapped
const X, W, H = 47e3, 4e3, 10.0
# Surface water mass of the summer runs (T_south_pwl / S_south_pwl at z = 0)
const T_SURF, S_SURF = 24.5378, 35.5830

eos_linear = SeawaterBuoyancy().equation_of_state
eos_teos = TEOS10EquationOfState(reference_density=ρ₀)

# background stratification: a B1-like summer profile, so the test also
# measures the error of linearizing α and β at the surface
T_bg(z) = T_SURF + 0.04 * z          # 2 °C cooler at 50 m
S_bg(z) = S_SURF - 0.012 * z         # 0.6 psu saltier at 50 m

# Oceananigans' linear EOS is b = g (α T - β S) by definition; TEOS-10 is
# b = -g ρ'/ρ₀ with α, β its local derivatives
α_β(eos::LinearEquationOfState) = (eos.thermal_expansion, eos.haline_contraction)
α_β(eos) = (SeawaterPolynomials.thermal_expansion(T_SURF, S_SURF, 0.0, eos),
            SeawaterPolynomials.haline_contraction(T_SURF, S_SURF, 0.0, eos))

buoyancy(T, S, z, eos::LinearEquationOfState) = g * (eos.thermal_expansion * T - eos.haline_contraction * S)
buoyancy(T, S, z, eos) = -g * (SeawaterPolynomials.ρ(T, S, z, eos) - ρ₀) / ρ₀

# max |f ∂v/∂z - ∂b/∂x| / max |∂b/∂x| over the front, by centred differences
function balance_error(ΔT, ΔS, eos)
    α, β = α_β(eos)
    Γ = front_gamma(ΔT, ΔS, α, β)
    T(x, z) = T_bg(z) - ΔT * front_xshape(x, X, W) * front_zshape(z, H)
    S(x, z) = S_bg(z) - ΔS * front_xshape(x, X, W) * front_zshape(z, H)
    b(x, z) = buoyancy(T(x, z), S(x, z), z, eos)
    v(x, z) = front_tw_v(x, z, X, W, H, Γ, g, f)
    δx, δz = 10.0, 0.01
    err, scale = 0.0, 0.0
    for x in range(X - 3W, X + 3W; length=61), z in range(-40.0, -0.5; length=40)
        bx = (b(x + δx, z) - b(x - δx, z)) / 2δx
        fvz = f * (v(x, z + δz) - v(x, z - δz)) / 2δz
        err = max(err, abs(fvz - bx))
        scale = max(scale, abs(bx))
    end
    return err / scale
end

@testset "front thermal wind" begin
    @testset "balance against the model EOS" begin
        # Linear (what the model runs, eos_choice = :linear): exact up to the
        # finite-difference truncation, (δx/W)² ~ 6e-6.
        # TEOS-10: α, β fixed at the surface water mass, so the error is the
        # nonlinearity of the EOS over the front and the stratification. The
        # combined T+S front is NOT tested: warm-offshore and fresh-inshore
        # nearly cancel in b (αΔT ≈ 4.4e-4, βΔS ≈ 3.6e-4), so a small absolute
        # error is a large fraction of the small gradient that is left. It is
        # printed for reference.
        cases = (("linear", eos_linear, (1.5, 0.0), 1e-5),
                 ("linear", eos_linear, (0.0, 0.5), 1e-5),
                 ("linear", eos_linear, (1.5, 0.5), 1e-5),
                 ("TEOS-10", eos_teos, (1.5, 0.0), 0.05),
                 ("TEOS-10", eos_teos, (0.0, 0.5), 0.05),
                 ("TEOS-10", eos_teos, (1.5, 0.5), Inf))
        for (name, eos, (ΔT, ΔS), tol) in cases
            e = balance_error(ΔT, ΔS, eos)
            @printf("  %-8s ΔT = %.1f, ΔS = %.1f: relative balance error %.2e%s\n",
                    name, ΔT, ΔS, e, isinf(tol) ? "  (not tested: T and S nearly cancel)" : "")
            @test e < tol
        end
    end

    α, β = α_β(eos_linear)
    Γ = front_gamma(1.5, 0.0, α, β)

    @testset "column transport" begin
        for x in (X - W, X, X + 2W), h in (5.0, 24.0, 50.0)
            n = 20_000
            dz = h / n
            quad = sum(front_tw_v(x, -h + (k - 0.5) * dz, X, W, H, Γ, g, f) for k in 1:n) * dz
            @test front_tw_V(x, h, X, W, H, Γ, g, f) ≈ quad rtol = 1e-6
        end
    end

    @testset "surface geostrophy" begin
        for x in range(X - 3W, X + 3W; length=13)
            δ = 1.0
            ηx = (front_tw_η(x + δ, X, W, H, Γ) - front_tw_η(x - δ, X, W, H, Γ)) / 2δ
            @test g * ηx ≈ f * front_tw_v(x, 0.0, X, W, H, Γ, g, f) rtol = 1e-5
        end
    end

    @testset "signs and decay" begin
        warm_offshore = front_gamma(1.5, 0.0, α, β)
        fresh_inshore = front_gamma(0.0, 0.5, α, β)
        @test front_tw_v(X, 0.0, X, W, H, warm_offshore, g, f) > 0
        @test front_tw_v(X, 0.0, X, W, H, fresh_inshore, g, f) < 0
        # surface-intensified, gone at the shelf floor and far from the front
        v0 = front_tw_v(X, 0.0, X, W, H, warm_offshore, g, f)
        @test abs(front_tw_v(X, -24.0, X, W, H, warm_offshore, g, f)) < 0.1 * abs(v0)
        @test abs(front_tw_v(X + 8W, 0.0, X, W, H, warm_offshore, g, f)) < 1e-5 * abs(v0)
        @printf("  surface thermal-wind speed at the front, ΔT = 1.5 K: %.3f m/s (linear EOS)\n", v0)
    end

    @testset "regression: the salinity front of earlier runs" begin
        old_xshape(x) = 0.5 * (1 - tanh((x - 20e3) / 4e3))
        old_zshape(z, Hf) = ifelse(Hf > 0, exp(z / max(Hf, 1e-6)), one(z))
        for x in (0.0, 15e3, 20e3, 30e3), z in (0.0, -10.0, -40.0), Hf in (0.0, 10.0)
            @test front_xshape(x, 20e3, 4e3) * front_zshape(z, Hf) == old_xshape(x) * old_zshape(z, Hf)
        end
    end
end
