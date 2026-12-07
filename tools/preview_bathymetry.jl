# preview_bathymetry.jl -- the bottom the model would use, without running it
#
# Builds the sweep's grid and immersed boundary on the CPU (as
# src/flow_over_shoals_sweep.jl does before the model is set up) for several
# bottom representations, and writes Oceananigans' own bottom_height for each
# to a NetCDF file for tools/preview_bathymetry.m.
#
#   julia --project tools/preview_bathymetry.jl [out.nc] [diamond|capeprofile]
#
# Geometry:
#   diamond   the roughness runs (RG_*_shoal, src/sweep/params_roughness.toml):
#             dshoal_diamond.jl, cape 25 km, 95 x 160 x 50 m (default)
#   capeprofile  dshoal_capeprofile_bottom (dshoal_diamond.jl): the same layout,
#             x-profiles from each coast, no minimum depth, its GEBCO-fit defaults
# Both at dx = 250 m, dz = 1 m. Cases:
#   raw     the analytic bottom(x, y) at cell centres
#   gfb     GridFittedBottom (the bottom stays raw; cells with centres below it are solid)
#   pc05    PartialCellBottom, minimum_fractional_cell_height = 0.5 (the roughness runs)
#   pc02    PartialCellBottom, minimum_fractional_cell_height = 0.2
#   pc01    PartialCellBottom, minimum_fractional_cell_height = 0.1

using Oceananigans
using Oceananigans.ImmersedBoundaries: PartialCellBottom
using NCDatasets

include(joinpath(@__DIR__, "..", "src", "dshoal_diamond.jl"))

out = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "plots", "preview_bathymetry.nc")
geometry = length(ARGS) >= 2 ? ARGS[2] : "diamond"

Ly, Lz = 160e3, 50.0
dx, dz = 250.0, 1.0
if geometry == "diamond"
    Lx = 95e3
    x_cape, y0 = 25e3, 60e3
    bottom = dshoal_diamond_bottom(Ly; Zs=-5.0, tip_depth=-13.0, crest_length=17e3, taper_length=3e3,
                                   sigma=4600.0, Zsh=-24.0, shoreface_width=10e3, break_distance=22e3,
                                   rise_width=2e3, h_deep=-50.0, cape_length=x_cape, shoal_y0=y0)
    desc = "RG_*_shoal: Diamond, cape 25 km, shoal_y0 60 km, dx 250 m, dz 1 m"
elseif geometry == "capeprofile"
    Lx = 95e3
    x_cape, y0 = 25e3, 60e3
    bottom = dshoal_capeprofile_bottom(Ly; cape_length=x_cape, shoal_y0=y0)
    desc = "capeprofile: cape 25 km, shoal_y0 60 km, GEBCO-fit defaults, no minimum depth, dx 250 m, dz 1 m"
else
    error("geometry must be diamond or capeprofile, not $geometry")
end
Nx, Ny, Nz = round(Int, Lx / dx), round(Int, Ly / dx), round(Int, Lz / dz)
@info "$geometry: $desc; $(Nx) x $(Ny) x $(Nz) cells"

grid = RectilinearGrid(CPU(); size=(Nx, Ny, Nz), halo=(5, 5, 4), x=(0, Lx), y=(0, Ly), z=(-Lz, 0),
                       topology=((Closed, Open), Open, Bounded))

xc = collect(xnodes(grid, Center())); yc = collect(ynodes(grid, Center()))
zf = collect(znodes(grid, Face()))

model_bottom(ib) = Array(interior(bottom_height_field(ImmersedBoundaryGrid(grid, ib))))[:, :, 1]

cases = [("raw",  [bottom(x, y) for x in xc, y in yc], "analytic bottom at cell centres"),
         ("gfb",  model_bottom(GridFittedBottom(bottom)), "GridFittedBottom"),
         ("pc05", model_bottom(PartialCellBottom(bottom; minimum_fractional_cell_height=0.5)), "PartialCellBottom, min_frac 0.5"),
         ("pc02", model_bottom(PartialCellBottom(bottom; minimum_fractional_cell_height=0.2)), "PartialCellBottom, min_frac 0.2"),
         ("pc01", model_bottom(PartialCellBottom(bottom; minimum_fractional_cell_height=0.1)), "PartialCellBottom, min_frac 0.1")]

isfile(out) && rm(out)
NCDataset(out, "c") do ds
    defDim(ds, "x", Nx); defDim(ds, "y", Ny); defDim(ds, "zf", Nz + 1)
    defVar(ds, "x", xc, ("x",)); defVar(ds, "y", yc, ("y",)); defVar(ds, "zf", zf, ("zf",))
    for (name, h, cdesc) in cases
        v = defVar(ds, name, Float64.(h), ("x", "y"))
        v.attrib["long_name"] = cdesc
        @info "$name: $cdesc, bottom $(round(minimum(h), digits=2)) to $(round(maximum(h), digits=2)) m"
    end
    ds.attrib["geometry"] = desc
    ds.attrib["x_cape"] = x_cape
    ds.attrib["y0"] = y0
end
@info "Wrote $out"
