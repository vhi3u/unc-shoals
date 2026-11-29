using Oceananigans.AbstractOperations: Integral, KernelFunctionOperation
using Oceananigans.Grids: static_column_depthᶜᶜᵃ

@inline wet_column(i, j, k, grid) = static_column_depthᶜᶜᵃ(i, j, grid) > 0

function add_cape_dye_output!(simulation, shelfbreak, sponge_width; overwrite_files, interval)
    model = simulation.model
    grid = model.grid
    u, v, _ = model.velocities
    dye = model.tracers.dye
    dye_x = @at (Face, Center, Center) dye
    dye_y = @at (Center, Face, Center) dye
    x = Array(xnodes(grid, Face()))
    y = Array(ynodes(grid, Face()))

    # The same face locations define the flux gates and the storage box.
    # A second offshore gate tests whether export persists past the shelf break.
    cross_shelf = (; u, dye=Field(dye_x), udye=Field(u * dye_x))
    alongshore = (; v, vdye=Field(v * dye_y))
    sections = (
        shelf = (; fields=cross_shelf,
                  indices=(argmin(abs.(x .- shelfbreak)), :, :)),
        outer = (; fields=cross_shelf,
                  indices=(argmin(abs.(x .- (shelfbreak + 10e3))), :, :)),
        south = (; fields=alongshore,
                  indices=(:, argmin(abs.(y .- sponge_width)), :)),
        north = (; fields=alongshore,
                  indices=(:, argmin(abs.(y .- (last(y) - sponge_width))), :)),
    )

    for (name, section) in pairs(sections)
        i, j, _ = section.indices
        gate = i isa Int ? x[i] : y[j]
        simulation.output_writers[name] = NetCDFWriter(model, section.fields;
            filename="cape_$(name).nc", section.indices,
            global_attributes=Dict("gate_m" => gate),
            schedule=AveragedTimeInterval(interval, window=interval), overwrite_files)
    end

    wet = KernelFunctionOperation{Center, Center, Nothing}(wet_column, grid)
    eta = Field(model.free_surface.displacement * wet)
    surface = (; eta, dye_column=Field(Integral(dye; dims=3)))
    simulation.output_writers[:cape_storage] = NetCDFWriter(model, surface;
        filename="cape_storage.nc", schedule=TimeInterval(interval), overwrite_files)
end
