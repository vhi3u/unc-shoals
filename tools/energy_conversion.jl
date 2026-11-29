# julia --project=. tools/energy_conversion.jl TIME_AVG_3D_FILE [last_fraction=0.4]
#
# Where the eddies get their energy: the EKE production terms from the 3D
# time averages, split into
#   HSP  horizontal shear production  -(<u'u'> ∂xU + <u'v'>(∂yU + ∂xV) + <v'v'> ∂yV)
#        mean-flow kinetic energy → EKE by lateral shear: BAROTROPIC
#        (shear-layer roll-up off the shoal and cape)
#   VSP  vertical shear production    -(<u'w'> ∂zU + <v'w'> ∂zV)
#   BC   buoyancy production          <w'b'> = g(α<w'T'> - β<w'S'>)
#        potential energy → EKE: BAROCLINIC (> 0 when eddies release APE)
# and the mean horizontal buoyancy gradient |∇h B|, the front the shoal
# builds (option 1: a shoal-made front would show up as BC > 0 over and
# downstream of the shoal, and a larger |∇h B| in the shoal run than in its
# cape-only twin).
#
# Primes are deviations from the mean over the records used (the last
# `last_fraction` of the run by default), so they include variability both
# within and between averaging windows: <u'v'> = mean(uv) - mean(u) mean(v).
# Needs uv, uw, vw in the averages: runs from 2026-11-29 on.
#
# Prints the volume integrals (m^5 s^-3; divide by the volume for W/kg) for
# the whole analysis region and for alongshore bands relative to the shoal,
# and writes depth-integrated maps of every term to
# energy_conversion_<label>.nc next to the input.
using NCDatasets
using Printf
using Statistics: mean

const G = 9.80665
const STRIP = 20e3          # inflow and outflow strips, excluded (Ls)

"""
    eddy_budget(m, Δx, Δy, Δz, wet, α, β)

Production terms from record-mean fields. `m` holds 3D arrays (x, y, z) of
the means of u, v, w, uu, vv, ww, uv, uw, vw, T, S, wT, wS. `wet` marks
fluid cells; a derivative is zero where either neighbour is dry. Returns
(; HSP, VSP, BC, EKE, gradB), each (x, y, z), zero in dry cells.
"""
function eddy_budget(m, Δx, Δy, Δz, wet, α, β)
    cov(ab, a, b) = @. ab - a * b
    uu, vv, ww = cov(m.uu, m.u, m.u), cov(m.vv, m.v, m.v), cov(m.ww, m.w, m.w)
    uv, uw, vw = cov(m.uv, m.u, m.v), cov(m.uw, m.u, m.w), cov(m.vw, m.v, m.w)
    wT, wS = cov(m.wT, m.w, m.T), cov(m.wS, m.w, m.S)

    Ux, Uy, Uz = ∂(m.u, 1, Δx, wet), ∂(m.u, 2, Δy, wet), ∂(m.u, 3, Δz, wet)
    Vx, Vy, Vz = ∂(m.v, 1, Δx, wet), ∂(m.v, 2, Δy, wet), ∂(m.v, 3, Δz, wet)
    B = @. G * (α * m.T - β * m.S)
    Bx, By = ∂(B, 1, Δx, wet), ∂(B, 2, Δy, wet)

    HSP = @. -(uu * Ux + uv * (Uy + Vx) + vv * Vy)
    VSP = @. -(uw * Uz + vw * Vz)
    BC = @. G * (α * wT - β * wS)
    EKE = @. (uu + vv + ww) / 2
    gradB = @. sqrt(Bx^2 + By^2)
    return map(a -> a .* wet, (; HSP, VSP, BC, EKE, gradB))
end

# centred difference along dimension d; one-sided at the edges and next to dry
# cells; zero where the cell itself is dry or has no wet neighbour
function ∂(a, d, h, wet)
    out = zero(a)
    n = size(a, d)
    for I in CartesianIndices(a)
        wet[I] || continue
        i = I[d]
        Ip = i < n ? Base.setindex(Tuple(I), i + 1, d) |> CartesianIndex : nothing
        Im = i > 1 ? Base.setindex(Tuple(I), i - 1, d) |> CartesianIndex : nothing
        p = !isnothing(Ip) && wet[Ip]
        q = !isnothing(Im) && wet[Im]
        out[I] = p && q ? (a[Ip] - a[Im]) / 2h :
                 p ? (a[Ip] - a[I]) / h :
                 q ? (a[I] - a[Im]) / h : 0.0
    end
    return out
end

read_coord(ds, names) = Float64.(ds[first(filter(n -> haskey(ds, n), names))][:])

function record_mean(ds, name, records)
    acc = nothing
    for r in records
        a = Float64.(coalesce.(ds[name][:, :, :, r], NaN))
        acc = isnothing(acc) ? a : acc .+ a
    end
    return acc ./ length(records)
end

function main(file; last_fraction=0.4)
    label = replace(basename(file), r"^time_avg_3d_sweep_" => "", r"\.nc$" => "")
    meta = joinpath(dirname(file), "sweep_metadata_sweep_$label.nc")
    α, β, y0 = 1.67e-4, 7.80e-4, NaN
    if isfile(meta)
        NCDataset(meta) do md
            α = Float64(get(md.attrib, "front_alpha", α))
            β = Float64(get(md.attrib, "front_beta", β))
            y0 = Float64(get(md.attrib, "shoal_y0", y0))
        end
    end

    NCDataset(file) do ds
        for name in ("uv", "uw", "vw")
            haskey(ds, name) || error("$file has no $name: the run predates the Reynolds-stress output (2026-11-29).")
        end
        x = read_coord(ds, ("x_caa", "xC", "x"))
        y = read_coord(ds, ("y_aca", "yC", "y"))
        z = read_coord(ds, ("z_aac", "zC", "z"))
        nt = length(ds["time"])
        # the first record is the writer's t = 0 placeholder (all zeros): skip it
        first_real = ds["time"][1] == 0 ? 2 : 1
        nt >= first_real || error("$file holds no completed averaging window yet.")
        n_use = max(1, round(Int, last_fraction * (nt - first_real + 1)))
        records = (nt - n_use + 1):nt
        t = ds["time"][records]
        @printf("%s: records %d-%d of %d\n", label, first(records), last(records), nt)

        names = (u="u_c", v="v_c", w="w_c", uu="uu", vv="vv", ww="ww", uv="uv", uw="uw", vw="vw",
                 T="T", S="S", wT="wT", wS="wS")
        m = map(n -> record_mean(ds, n, records), names)
        # immersed cells are NaN or exactly zero salinity in the averages
        wet = @. isfinite(m.S) & (m.S > 1)
        m = map(a -> replace(a, NaN => 0.0), m)

        Δx, Δy, Δz = x[2] - x[1], y[2] - y[1], z[2] - z[1]
        terms = eddy_budget(m, Δx, Δy, Δz, wet, α, β)

        Ly = y[end] + Δy / 2
        isnan(y0) && (y0 = Ly / 2)
        bands = ((name="whole region", lo=STRIP, hi=Ly - STRIP),
                 (name="upstream of shoal", lo=STRIP, hi=y0),
                 (name="shoal lee (0-25 km)", lo=y0, hi=y0 + 25e3),
                 (name="farther downstream", lo=y0 + 25e3, hi=Ly - STRIP))
        dV = Δx * Δy * abs(Δz)
        @printf("\n%-22s %11s %11s %11s %11s %9s  (volume integrals, m^5/s^3; EKE m^5/s^2)\n",
                "band", "HSP", "VSP", "BC", "EKE", "BC/prod")
        for b in bands
            j = findall(v -> b.lo <= v < b.hi, y)
            s(a) = sum(a[:, j, :]) * dV
            hsp, vsp, bc = s(terms.HSP), s(terms.VSP), s(terms.BC)
            @printf("%-22s %11.3e %11.3e %11.3e %11.3e %9.2f\n", b.name, hsp, vsp, bc, s(terms.EKE),
                    bc / (abs(hsp) + abs(vsp) + abs(bc)))
        end
        println("\nBC/prod = BC / (|HSP| + |VSP| + |BC|): near +1 baroclinic, near 0 barotropic, < 0 eddies build APE.")

        out = joinpath(dirname(file), "energy_conversion_$label.nc")
        NCDataset(out, "c") do o
            defDim(o, "x", length(x)); defDim(o, "y", length(y))
            defVar(o, "x", x, ("x",)); defVar(o, "y", y, ("y",))
            for (k, a) in pairs(terms)
                integral = dropdims(sum(a; dims=3); dims=3) .* abs(Δz)
                defVar(o, "$(k)_depth_integrated", integral, ("x", "y"))
            end
            o.attrib["source"] = file
            o.attrib["records"] = "$(first(records))-$(last(records)) of $nt (days $(t[1] / 86400)-$(t[end] / 86400))"
            o.attrib["alpha"] = α
            o.attrib["beta"] = β
        end
        println("Depth-integrated maps: $out")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("usage: julia --project=. tools/energy_conversion.jl TIME_AVG_3D_FILE [last_fraction]")
    main(ARGS[1]; last_fraction=length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 0.4)
end
