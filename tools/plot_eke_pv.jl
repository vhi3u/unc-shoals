# julia --project=. tools/plot_eke_pv.jl [LABEL ...]
# julia --project=. tools/plot_eke_pv.jl DSE_v0050_shoal DSE_v0050_cape DSE_v0075_shoal DSE_v0075_cape
#
# Chor & Wenegrat (2025) Figs. 3 and 5 for our runs: horizontal sections at
# one depth (default z = -12 m, mid-depth on the 24 m shelf, so the shoal
# crest and the cape are dry and show grey like their headland), one column
# per run, from the 3D time averages time_avg_3d_sweep_<label>.nc:
#
#   row 1  EKE = (<u'²> + <v'²> + <w'²>)/2 over the last N_WINDOWS averaging
#          windows (default 1), log10 colour. A window is 5 days in cape_dye
#          runs (all DSE/DSV runs) and 10 days otherwise. Primes are
#          deviations from the mean over those windows, so with one window
#          this is the variance at periods shorter than the window.
#   row 2  Ertel PV of the time-mean flow over the same windows,
#            q = (f + ∂x V - ∂y U) ∂z B - ∂z V ∂x B + ∂z U ∂y B,
#          B = g(α T - β S) with the model's α, β (sweep metadata), w terms
#          dropped (hydrostatic), normalised by N∞² f as in their Fig. 5, with
#          N∞² the mean ∂z B at this depth in the inflow strip (y < 20 km), so
#          ambient water is 1. q < 0 is where the flow can go symmetrically or
#          centrifugally unstable: the separating cape/shoal boundary layer.
#          This is the PV of the MEAN flow (the slices hold no 3D PV), so it
#          is smooth by construction; their Fig. 5 is a filtered snapshot.
#
# Options (environment): PLOT_Z=-12 (m), N_WINDOWS=1, PV_CLIM=4 (their ±4),
# EKE_CLIM="-5,-2.5" (log10 m² s⁻²), FILTER_KM=0 (box filter on the PV,
# their 15 m filter is ~7 cells; ours is not needed for a time mean).
# Writes animations/eke_pv_<labels>.png.
ENV["GKSwstype"] = "100"
using NCDatasets
using Printf
using Statistics: mean
using Plots

const ROOT = dirname(@__DIR__)
const SWEEP_ROOT = get(ENV, "SWEEP_ROOT",
    isdir("/glade/derecho/scratch/nguyen") ? "/glade/derecho/scratch/nguyen/unc-shoals/sweep_output" :
                                             joinpath(ROOT, "sweep_output"))
const PLOT_Z = parse(Float64, get(ENV, "PLOT_Z", "-12"))
const N_WINDOWS = parse(Int, get(ENV, "N_WINDOWS", "1"))
const PV_CLIM = parse(Float64, get(ENV, "PV_CLIM", "4"))
const EKE_CLIM = Tuple(parse.(Float64, split(get(ENV, "EKE_CLIM", "-5,-2.5"), ",")))
const FILTER_KM = parse(Float64, get(ENV, "FILTER_KM", "0"))
const G = 9.80665
const F0 = 2 * 7.292115e-5 * sind(35.2480)
const STRIP = 20e3

function find_run(label)
    file = "time_avg_3d_sweep_$(label).nc"
    hits = String[]
    for d in readdir(SWEEP_ROOT; join=true)
        isdir(d) || continue
        isfile(joinpath(d, file)) && push!(hits, d)
        for e in readdir(d; join=true)
            isdir(e) && isfile(joinpath(e, file)) && push!(hits, e)
        end
    end
    isempty(hits) && error("$(file) not found under $(SWEEP_ROOT)")
    length(hits) > 1 && error("$(label) is in more than one place:\n  " * join(hits, "\n  "))
    return only(hits)
end

# centred difference along d, one-sided next to dry cells, NaN if no wet neighbour
function deriv(a, d, h, wet)
    out = fill(NaN, size(a))
    n = size(a, d)
    for I in CartesianIndices(a)
        wet[I] || continue
        i = I[d]
        Ip = i < n ? CartesianIndex(Base.setindex(Tuple(I), i + 1, d)) : nothing
        Im = i > 1 ? CartesianIndex(Base.setindex(Tuple(I), i - 1, d)) : nothing
        p = !isnothing(Ip) && wet[Ip]
        q = !isnothing(Im) && wet[Im]
        out[I] = p && q ? (a[Ip] - a[Im]) / 2h : p ? (a[Ip] - a[I]) / h : q ? (a[I] - a[Im]) / h : NaN
    end
    return out
end

# box filter of half-width r cells over wet, finite cells
function boxfilter(a, r)
    r == 0 && return a
    out = fill(NaN, size(a))
    for j in axes(a, 2), i in axes(a, 1)
        isfinite(a[i, j]) || continue
        v = [a[ii, jj] for ii in max(1, i - r):min(size(a, 1), i + r), jj in max(1, j - r):min(size(a, 2), j + r)
             if isfinite(a[ii, jj])]
        out[i, j] = mean(v)
    end
    return out
end

function fields(label)
    dir = find_run(label)
    α, β = 1.67e-4, 7.80e-4
    NCDataset(joinpath(dir, "sweep_metadata_sweep_$(label).nc")) do md
        α = Float64(get(md.attrib, "front_alpha", α)); β = Float64(get(md.attrib, "front_beta", β))
    end
    NCDataset(joinpath(dir, "time_avg_3d_sweep_$(label).nc")) do ds
        x = Float64.(ds["x_caa"][:]); y = Float64.(ds["y_aca"][:]); z = Float64.(ds["z_aac"][:])
        t = Float64.(ds["time"].var[:]) ./ 86400
        nt = length(t)
        first_real = t[1] == 0 ? 2 : 1
        recs = max(first_real, nt - N_WINDOWS + 1):nt
        k = argmin(abs.(z .- PLOT_Z))
        ks = max(1, k - 1):min(length(z), k + 1)
        kc = findfirst(==(k), ks)
        rd(n) = mean(Float64.(coalesce.(ds[n][:, :, ks, r], NaN)) for r in recs)
        U, V, W, T, S = rd("u_c"), rd("v_c"), rd("w_c"), rd("T"), rd("S")
        uu, vv, ww = rd("uu"), rd("vv"), rd("ww")
        wet = @. isfinite(S) & (S > 1)
        B = @. G * (α * T - β * S)
        Δx, Δy, Δz = x[2] - x[1], y[2] - y[1], z[2] - z[1]
        Vx, Uy = deriv(V, 1, Δx, wet), deriv(U, 2, Δy, wet)
        Uz, Vz, Bz = deriv(U, 3, Δz, wet), deriv(V, 3, Δz, wet), deriv(B, 3, Δz, wet)
        Bx, By = deriv(B, 1, Δx, wet), deriv(B, 2, Δy, wet)
        q = @. (F0 + Vx - Uy) * Bz - Vz * Bx + Uz * By
        EKE = @. (uu - U^2 + vv - V^2 + ww - W^2) / 2
        sl(a) = (b = a[:, :, kc]; b[.!wet[:, :, kc]] .= NaN; b)
        q2, E2, Bz2 = sl(q), sl(EKE), sl(Bz)
        inflow = [isfinite(Bz2[i, j]) && y[j] < STRIP for i in eachindex(x), j in eachindex(y)]
        N2 = mean(Bz2[inflow])
        r = round(Int, FILTER_KM * 1e3 / Δx / 2)
        @info @sprintf("%-18s z = %.1f m, days %.0f-%.0f, N∞² = %.2e s⁻², min q/(N²f) = %.2f",
            label, z[k], t[recs[1]] - (t[2] - t[1]), t[recs[end]], N2, minimum(filter(isfinite, q2)) / (N2 * F0))
        return (; label, x, y, z=z[k], days=(t[recs[1]] - (t[2] - t[1]), t[recs[end]]),
                  logE=log10.(max.(E2, 1e-12)), qn=boxfilter(q2 ./ (N2 * F0), r))
    end
end

labels = isempty(ARGS) ? ["DSE_v0050_shoal", "DSE_v0050_cape", "DSE_v0075_shoal", "DSE_v0075_cape"] : ARGS
runs = [fields(l) for l in labels]

ylims_ = (STRIP, maximum(runs[1].y) - STRIP) ./ 1e3
panels = Any[]
common = (; aspect_ratio=:equal, background_color_inside=:grey70, framestyle=:box,
            ylims=ylims_, xlabel="x (km)", titlefontsize=10, guidefontsize=9)
for (row, (key, clims, cmap, cl)) in enumerate(((:logE, EKE_CLIM, :thermal, "log₁₀ EKE (m² s⁻²)"),
                                                (:qn, (-PV_CLIM, PV_CLIM), cgrad(:RdBu, rev=true), "q / (N∞² f)")))
    for (c, r) in enumerate(runs)
        a = getfield(r, key)
        ttl = row == 1 ? @sprintf("%s\nz = %.0f m, days %.0f-%.0f", r.label, r.z, r.days...) : ""
        push!(panels, heatmap(r.x ./ 1e3, r.y ./ 1e3, a'; clims, c=cmap, title=ttl,
            colorbar=c == length(runs), colorbar_title=cl,
            ylabel=c == 1 ? "y (km)" : "", common...))
    end
end
n = length(runs)
# the last column carries the colour bar: give it the extra width
w = [fill(1.0, n - 1); 1.6]
fig = plot(panels...; layout=grid(2, n; widths=w ./ sum(w)), size=(330n + 110, 1000),
           left_margin=4Plots.mm, bottom_margin=4Plots.mm)
outdir = joinpath(ROOT, "animations"); mkpath(outdir)
out = joinpath(outdir, "eke_pv_" * join(labels[1:min(2, end)], "_") * (n > 2 ? "_etc" : "") * ".png")
savefig(fig, out)
println("wrote ", out)
