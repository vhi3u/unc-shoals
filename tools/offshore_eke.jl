# julia --project=. tools/offshore_eke.jl LABEL [LABEL ...]
# julia --project=. tools/offshore_eke.jl DSE_v0050_shoal DSE_v0050_cape DSV_v0050_shoal DSV_v0050_cape
#
# Is the offshore eddy field spin-up, shoal export, or background? Reads the
# 6-hourly surface slice top_sweep_<label>.nc of each run (u_c, v_c, Ro) and,
# downstream of the shoal (y from shoal_y0 + 10 km to Ly - 20 km, the outflow
# strip excluded), computes per snapshot, over wet cells of two boxes:
#   offshore  x 55-75 km  seaward of the separated jet, inshore of the east
#                         strip (x > 80 km in the DSE runs)
#   wake      x  0-40 km  between the coast and the jet: the shoal/cape wake
# the box means of
#   KE   = (u² + v²)/2
#   EKE  = (u'² + v'²)/2, u' = u - its centred RUNMEAN_DAYS running mean at
#          that point (so a slowly drifting mean does not count as eddies)
#   Ro_rms = sqrt(<Ro²>), what makes the Ro panel look busy
# and, over the full x range of the same y band, the y-mean EKE as a function
# of x, time-averaged over an early (10-30 % of the run) and a late (last
# 40 %) window.
#
# Reading the result, for each shoal/cape twin:
#   offshore EKE falls by >2x from early to late   -> spin-up transient: start
#                                                     the analysis later
#   late offshore EKE shoal/cape > ~1.5            -> the shoal exports it:
#                                                     the signal, keep it
#   steady and shoal ≈ cape                        -> cape/background: the
#                                                     shoal-minus-cape difference
#                                                     removes it
# These thresholds are rough; look at the figure.
#
# Writes animations/offshore_eke_<first label>_etc.png and prints a table.
# Box limits can be overridden: OFFSHORE_X="55,75" WAKE_X="0,40" (km),
# RUNMEAN_DAYS=10. SWEEP_ROOT defaults to the Derecho scratch sweep_output
# (the repo's sweep_output/ off Derecho).
ENV["GKSwstype"] = "100"   # headless GR
using NCDatasets
using Printf
using Statistics: mean
using Plots

const ROOT = dirname(@__DIR__)
const SWEEP_ROOT = get(ENV, "SWEEP_ROOT",
    isdir("/glade/derecho/scratch/nguyen") ? "/glade/derecho/scratch/nguyen/unc-shoals/sweep_output" :
                                             joinpath(ROOT, "sweep_output"))
parse_range(s) = Tuple(parse.(Float64, split(s, ",")) .* 1e3)
const OFFSHORE_X = parse_range(get(ENV, "OFFSHORE_X", "55,75"))
const WAKE_X = parse_range(get(ENV, "WAKE_X", "0,40"))
const RUNMEAN_DAYS = parse(Float64, get(ENV, "RUNMEAN_DAYS", "10"))
const OUTFLOW_STRIP = 20e3

# the run directory: sweep_output/<dir>/ or sweep_output/<cluster>/<dir>/
# holding top_sweep_<label>.nc
function find_run(label)
    file = "top_sweep_$(label).nc"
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

# centred running mean along dim 3 over w records (truncated at the ends)
function runmean(a, w)
    n = size(a, 3)
    h = w ÷ 2
    c = cat(zeros(size(a, 1), size(a, 2), 1), cumsum(Float64.(a); dims=3); dims=3)
    out = similar(a, Float64)
    for k in 1:n
        lo, hi = max(1, k - h), min(n, k + h)
        @views out[:, :, k] .= (c[:, :, hi + 1] .- c[:, :, lo]) ./ (hi - lo + 1)
    end
    return out
end

readslab(ds, name, is, js) = Float64.(ds[name].var[is, js, 1, :])

# KE, EKE and Ro² as (x, y, t) over the slab, and the wet mask (x, y)
function slab_fields(ds, is, js, w)
    u = readslab(ds, "u_c", is, js)
    v = readslab(ds, "v_c", is, js)
    Ro = readslab(ds, "Ro", is, js)
    wet = dropdims(any((u .!= 0) .| (v .!= 0); dims=3); dims=3)
    KE = @. (u^2 + v^2) / 2
    up = u .- runmean(u, w)
    vp = v .- runmean(v, w)
    EKE = @. (up^2 + vp^2) / 2
    return KE, EKE, Ro .^ 2, wet
end

wetmean(a, wet, k) = (s = 0.0; n = 0;
    for I in CartesianIndices(wet); wet[I] && (s += a[I, k]; n += 1); end; n > 0 ? s / n : NaN)

function box_series(ds, is, js, w)
    KE, EKE, Ro2, wet = slab_fields(ds, is, js, w)
    nt = size(KE, 3)
    return (; KE=[wetmean(KE, wet, k) for k in 1:nt],
              EKE=[wetmean(EKE, wet, k) for k in 1:nt],
              Ro_rms=[sqrt(wetmean(Ro2, wet, k)) for k in 1:nt])
end

# y-mean (wet) EKE at each x, time-averaged over records ks; x in chunks
function eke_profile(ds, nx, js, w, windows; chunk=32)
    prof = [fill(NaN, nx) for _ in windows]
    for i0 in 1:chunk:nx
        is = i0:min(nx, i0 + chunk - 1)
        _, EKE, _, wet = slab_fields(ds, is, js, w)
        for (p, ks) in zip(prof, windows), (ii, i) in enumerate(is)
            m = wet[ii, :]
            any(m) || continue
            p[i] = mean(mean(EKE[ii, m, k]) for k in ks)
        end
    end
    return prof
end

function analyse(label)
    dir = find_run(label)
    md = NCDataset(joinpath(dir, "sweep_metadata_sweep_$(label).nc")) do m
        (; y0=Float64(m.attrib["shoal_y0"]), Ly=Float64(m.attrib["Ly"]), v0=Float64(m.attrib["v0"]),
           ew=haskey(m.attrib, "east_sponge_width") ? Float64(m.attrib["east_sponge_width"]) : 0.0)
    end
    NCDataset(joinpath(dir, "top_sweep_$(label).nc")) do ds
        x = Float64.(ds["x_caa"].var[:]); y = Float64.(ds["y_aca"].var[:])
        t = Float64.(ds["time"].var[:]) ./ 86400
        nt = length(t)
        w = max(1, round(Int, RUNMEAN_DAYS / (t[2] - t[1])))
        js = findall(y -> md.y0 + 10e3 <= y <= md.Ly - OUTFLOW_STRIP, y)
        js = first(js):last(js)
        sel(r) = (is = findall(xx -> r[1] <= xx <= r[2], x); first(is):last(is))
        off = box_series(ds, sel(OFFSHORE_X), js, w)
        wake = box_series(ds, sel(WAKE_X), js, w)
        early = max(1, round(Int, 0.1nt)):round(Int, 0.3nt)
        late = round(Int, 0.6nt):nt - w ÷ 2   # the running mean is truncated in the last w/2
        prof = eke_profile(ds, length(x), js, w, (early, late))
        @info @sprintf("%-18s %s  (%d records, %.0f d, running mean %d records)", label, dir, nt, t[end], w)
        return (; label, t, x, off, wake, early, late, prof, md)
    end
end

labels = isempty(ARGS) ? ["DSE_v0050_shoal", "DSE_v0050_cape", "DSE_v0075_shoal", "DSE_v0075_cape"] : ARGS
runs = [analyse(l) for l in labels]

# ── table ──
println()
@printf("Boxes: offshore x %.0f-%.0f km, wake x %.0f-%.0f km; y shoal_y0+10 km to Ly-20 km\n",
    OFFSHORE_X ./ 1e3..., WAKE_X ./ 1e3...)
@printf("EKE in 1e-4 m^2 s^-2; early = 10-30 %% of the run, late = last 40 %%\n\n")
@printf("%-18s %9s %9s %7s %9s %9s %9s %7s %9s\n", "run", "off early", "off late", "late/e",
    "Ro_rms", "wake ear", "wake late", "late/e", "off/wake")
for r in runs
    oe, ol = mean(r.off.EKE[r.early]), mean(r.off.EKE[r.late])
    we, wl = mean(r.wake.EKE[r.early]), mean(r.wake.EKE[r.late])
    @printf("%-18s %9.2f %9.2f %7.2f %9.3f %9.2f %9.2f %7.2f %9.2f\n", r.label, 1e4oe, 1e4ol, ol / oe,
        mean(r.off.Ro_rms[r.late]), 1e4we, 1e4wl, wl / we, ol / wl)
end

# shoal/cape pairs: same label with _shoal -> _cape
println()
for r in runs
    endswith(r.label, "_shoal") || continue
    i = findfirst(q -> q.label == replace(r.label, "_shoal" => "_cape"), runs)
    isnothing(i) && continue
    c = runs[i]
    so, co = mean(r.off.EKE[r.late]), mean(c.off.EKE[c.late])
    decay = so / mean(r.off.EKE[r.early])
    trend = decay < 0.5 ? "decaying (spin-up transient)" : decay > 1.5 ? "growing" : "steady"
    verdict = decay < 0.5 ? trend :
              so / co > 1.5 ? "$(trend), shoal > cape: shoal export" :
              so / co < 1 / 1.5 ? "$(trend), cape > shoal" : "$(trend), shoal ≈ cape: background"
    @printf("%-18s late offshore EKE shoal/cape = %.2f, late/early = %.2f  -> %s\n",
        replace(r.label, "_shoal" => ""), so / co, decay, verdict)
end

# ── figure ──
style(l) = endswith(l, "_cape") ? :dash : :solid
colours = Dict{String,Any}()
palette_ = [:black, :royalblue, :firebrick, :darkorange, :seagreen, :purple]
colour(l) = get!(colours, replace(l, r"_(shoal|cape)$" => ""), palette_[length(colours) % length(palette_) + 1])
p1 = plot(title="offshore box EKE", ylabel="m² s⁻²", xlabel="day")
p2 = plot(title="offshore box Ro rms", xlabel="day")
p3 = plot(title="wake box EKE", ylabel="m² s⁻²", xlabel="day")
p4 = plot(title="y-mean EKE, late window (thin: early)", xlabel="x (km)", ylabel="m² s⁻²")
for r in runs
    kw = (; label=r.label, ls=style(r.label), c=colour(r.label), lw=1.5)
    plot!(p1, r.t, r.off.EKE; kw...)
    plot!(p2, r.t, r.off.Ro_rms; kw..., label="")
    plot!(p3, r.t, r.wake.EKE; kw..., label="")
    plot!(p4, r.x ./ 1e3, r.prof[2]; kw..., label="")
    plot!(p4, r.x ./ 1e3, r.prof[1]; kw..., lw=0.6, alpha=0.6, label="")
end
for p in (p4,), xb in (OFFSHORE_X, WAKE_X)
    vspan!(p, collect(xb ./ 1e3); c=:grey, alpha=0.12, label="")
end
fig = plot(p1, p2, p3, p4; layout=(2, 2), size=(1300, 900), legend=:topright, margin=5Plots.mm)
outdir = joinpath(ROOT, "animations"); mkpath(outdir)
out = joinpath(outdir, "offshore_eke_" * join(labels[1:min(2, end)], "_") * (length(labels) > 2 ? "_etc" : "") * ".png")
savefig(fig, out)
println("\nwrote ", out)
