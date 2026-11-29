# julia --project=. tools/les_to_vishoals.jl LES_OUTPUT_DIR
#
# Converts an LES run's slices (src/les_diamond_real.jl) into the files
# vishoals.m reads, so the standard animation works on the LES:
#   top.nc      (surface XY)          → top_<tag>.nc
#   axis_xz.nc  (XZ along the shoal)  → midy_<tag>.nc
# where <tag> is the run directory's name. The LES writes u, v, w on faces,
# ωz on (face, face, center) and buoyancy b, with no T or S. vishoals.m has a
# no-T/S branch that draws u, v, Ro and KE, so this writes, on cell centres:
#   u_c, v_c, w_c   velocities averaged to centres
#   Ro              ωz / f, with f from the run's metadata.nc
#   KE              (u_c² + v_c² + w_c²) / 2
# Face → centre: (a[i] + a[i+1]) / 2, wrapping around in a periodic
# direction (as many faces as centres). Immersed cells stay 0, which
# vishoals.m masks.
#
# Run tools/run_vishoals_les.sh instead of calling this directly: it converts
# and then animates with clipping off (the LES domain is in model units, and
# vishoals' default clip window is 0-100 km by 20-200 km).
using NCDatasets

# Oceananigans names a dimension by its location in (x, y, z), e.g. x_faa is
# x at faces, y_afa y at faces. Is dimension `name` (the d-th) on faces?
isface(name, d) = String(name)[2+d] == 'f'
centre_name(d) = ("x_caa", "y_aca", "z_aac")[d]

# average dimension d of a from nf faces to nc centres: bounded has nc + 1
# faces, periodic nc (wrap around), a sliced dimension 1 (nothing to do)
function to_centres(a, d, nc)
    nf = size(a, d)
    nf == nc + 1 && return (selectdim(a, d, 1:nc) .+ selectdim(a, d, 2:nc+1)) ./ 2
    nf == nc && return (a .+ circshift(a, ntuple(i -> i == d ? -1 : 0, ndims(a)))) ./ 2
    nf == 1 && return a
    error("dimension $d: $nf faces against $nc centres")
end

# a variable as (x, y, z, time) on cell centres
function centred(ds, name)
    v = ds[name]
    a = Float64.(coalesce.(v[:, :, :, :], 0.0))
    replace!(a, NaN => 0.0)
    for (d, dim) in enumerate(dimnames(v)[1:3])
        isface(dim, d) || continue
        nc = length(ds[centre_name(d)])
        a = to_centres(a, d, size(a, d) == 1 ? 1 : nc)
    end
    return a
end

function convert(src, dst, f)
    NCDataset(src) do ds
        # each centre coordinate as written (length 1 in the sliced direction)
        coords = [Float64.(ds[centre_name(d)][:]) for d in 1:3]
        t = Float64.(ds["time"][:])
        u, v, w = centred(ds, "u"), centred(ds, "v"), centred(ds, "w")
        Ro = centred(ds, "ωz") ./ f
        KE = (u .^ 2 .+ v .^ 2 .+ w .^ 2) ./ 2
        size(u)[1:3] == Tuple(length.(coords)) || error("$src: velocities $(size(u)) do not match the centre grid $(length.(coords))")
        NCDataset(dst, "c") do o
            for d in 1:3
                defDim(o, centre_name(d), length(coords[d]))
                defVar(o, centre_name(d), coords[d], (centre_name(d),))
            end
            defDim(o, "time", length(t)); defVar(o, "time", t, ("time",))
            for (name, a) in (("u_c", u), ("v_c", v), ("w_c", w), ("Ro", Ro), ("KE", KE))
                defVar(o, name, Float32.(a), ("x_caa", "y_aca", "z_aac", "time"))
            end
            o.attrib["source"] = src
            o.attrib["note"] = "LES slices on cell centres for vishoals.m (tools/les_to_vishoals.jl); Ro = ωz / f"
        end
        println("wrote $dst  ($(join(length.(coords), " x ")), $(length(t)) records)")
    end
end

function main(dir)
    dir = rstrip(dir, '/')
    tag = basename(dir)
    meta = joinpath(dir, "metadata.nc")
    isfile(meta) || error("no metadata.nc in $dir")
    f = NCDataset(m -> Float64(m.attrib["f"]), meta)
    for (src, prefix) in (("top.nc", "top_"), ("axis_xz.nc", "midy_"))
        path = joinpath(dir, src)
        isfile(path) || error("missing $path")
        convert(path, joinpath(dir, prefix * tag * ".nc"), f)
    end
    println("tag: $tag")
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("usage: julia --project=. tools/les_to_vishoals.jl LES_OUTPUT_DIR")
    main(ARGS[1])
end
