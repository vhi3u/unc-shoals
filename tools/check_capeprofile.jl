# check_capeprofile.jl -- do the capeprofile bathymetry's sweep knobs do what they say?
#
#   julia --project tools/check_capeprofile.jl [out.nc]
#
# Evaluates dshoal_capeprofile_bottom (src/dshoal_diamond.jl) on the RG
# layout (95 x 160 km, dx = 250 m, cape 25 km, y0 = 60 km), with no grid or
# model: the analytic bottom at cell centres. One case per value, varying one
# knob at a time from the defaults (the GEBCO fit), plus the cape-only twin.
# tools/check_capeprofile.m measures and plots them.

include(joinpath(@__DIR__, "..", "src", "dshoal_diamond.jl"))
using NCDatasets

out = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "plots", "check_capeprofile.nc")

Lx, Ly, dx = 95e3, 160e3, 250.0
y0 = 60e3
x = collect(dx/2:dx:Lx); y = collect(dx/2:dx:Ly)

knobs = [("Zs", [0.0, -5.0, -10.0]),
         ("tip_depth", [-10.0, -14.8, -20.0]),
         ("crest_length", [10e3, 17e3, 25e3]),
         ("sigma", [2.5e3, 4.4e3, 8e3]),
         ("Zsh", [-20.0, -26.3, -35.0])]
cases = Any[("base", "defaults", NamedTuple())]
for (k, vals) in knobs, v in vals
    push!(cases, ("$(k)_$(v)", "$k = $v", NamedTuple{(Symbol(k),)}((v,))))
end
push!(cases, ("noshoal", "cape only (Zs = tip_depth = -50)", (Zs=-50.0, tip_depth=-50.0)))
for k in ("Zsh",), v in (-20.0, -35.0)                   # cape-only twins of the Zsh cases (the shoal's relief)
    push!(cases, ("noshoal_$(k)_$(v)", "cape only, $k = $v", (Zs=-50.0, tip_depth=-50.0, Zsh=v)))
end

isfile(out) && rm(out)
NCDataset(out, "c") do ds
    defDim(ds, "x", length(x)); defDim(ds, "y", length(y))
    defVar(ds, "x", x, ("x",)); defVar(ds, "y", y, ("y",))
    for (name, desc, kw) in cases
        b = dshoal_capeprofile_bottom(Ly; shoal_y0=y0, kw...)
        v = defVar(ds, replace(name, "." => "p", "-" => "m"), [b(xi, yj) for xi in x, yj in y], ("x", "y"))
        v.attrib["long_name"] = desc
        for (k, val) in pairs(kw); v.attrib[String(k)] = Float64(val); end
    end
    ds.attrib["y0"] = y0; ds.attrib["cape_length"] = 25e3
end
println("Wrote $out ($(length(cases)) cases)")
