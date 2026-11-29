# julia --project=. tools/check_cape_export.jl SWEEP_OUTPUT [--dx METRES]
using NCDatasets
using Printf
using Statistics: mean
using TOML

const DAY = 86400
const WINDOW_DAYS = 5
const CAPE_TABLE = joinpath(@__DIR__, "..", "src", "sweep", "params_cape_export.toml")

function records(ds, days)
    times = ds["time"][:]
    return map(days) do day
        index = findfirst(t -> isapprox(t, day * DAY; atol=1, rtol=0), times)
        isnothing(index) && error("Missing day $day in $(NCDatasets.path(ds)). Check that the job finished.")
        index
    end
end

# Slice outputs may retain a singleton dimension at the selected face.
# Read only the requested time records and retain the two varying axes.
function plane(ds, name, record, n1, n2)
    variable = ds[name]
    indices = (ntuple(_ -> Colon(), ndims(variable) - 1)..., record)
    return reshape(Float64.(variable[indices...]), n1, n2)
end

function read_cross_shelf(run, gate, stops, south, north)
    NCDataset(joinpath(run, "cape_$gate.nc")) do ds
        y = ds["y_aca"][:]
        z = ds["z_aac"][:]
        use = findall(x -> south < x < north, y)
        area = (y[2] - y[1]) * (z[2] - z[1])
        ids = records(ds, stops)
        u, dye, udye = map(("u", "dye", "udye")) do name
            [plane(ds, name, id, length(y), length(z))[use, :] for id in ids]
        end
        return (; x=ds.attrib["gate_m"], area, u, dye, udye)
    end
end

function read_alongshore(run, gate, stops, east)
    NCDataset(joinpath(run, "cape_$gate.nc")) do ds
        x = ds["x_caa"][:]
        z = ds["z_aac"][:]
        use = findall(<(east), x)
        area = (x[2] - x[1]) * (z[2] - z[1])
        ids = records(ds, stops)
        volume, dye = map(("v", "vdye")) do name
            [area * sum(plane(ds, name, id, length(x), length(z))[use, :]) for id in ids]
        end
        return (; volume, dye)
    end
end

function read_storage(run, edges, east, south, north)
    NCDataset(joinpath(run, "cape_storage.nc")) do ds
        x = ds["x_caa"][:]
        y = ds["y_aca"][:]
        ix = findall(<(east), x)
        iy = findall(v -> south < v < north, y)
        area = (x[2] - x[1]) * (y[2] - y[1])
        ids = records(ds, edges)
        return map(("eta", "dye_column")) do name
            [area * sum(plane(ds, name, id, length(x), length(y))[ix, iy]) for id in ids]
        end
    end
end

function read_wake_moments(run, stops)
    files = filter(name -> startswith(name, "time_avg_3d_") && endswith(name, ".nc"), readdir(run))
    length(files) == 1 || error("Expected one time_avg_3d_*.nc in $run")
    NCDataset(joinpath(run, only(files))) do ds
        x = findall(v -> 52e3 < v < 65e3, ds["x_caa"][:])
        y = findall(v -> 85e3 < v < 130e3, ds["y_aca"][:])
        (isempty(x) || isempty(y)) && error("The wake box falls outside $run")
        # This offshore box is over the flat basin floor in both Diamond cases.
        ids = records(ds, stops)
        return map(("u_c", "v_c", "w_c", "uu", "vv", "ww")) do name
            variable = ds[name]
            [Float64.(variable[first(x):last(x), first(y):last(y), :, id]) for id in ids]
        end
    end
end

function gate_flux(gate, use)
    u = mean(gate.u[use])
    dye = mean(gate.dye[use])
    total = gate.area * sum(mean(gate.udye[use]))
    steady = gate.area * sum(u .* dye)
    return (; volume=gate.area * sum(u), total, eddy=total - steady)
end

function wake_eke(moments, use)
    u, v, w, uu, vv, ww = map(blocks -> mean(blocks[use]), moments)
    # Full-period EKE uses the full-period mean velocities.
    return 0.5 * mean(uu .+ vv .+ ww .- u.^2 .- v.^2 .- w.^2)
end

function summarize_run(run, edges)
    stops = edges[2:end]
    south, north = map(("south", "north")) do gate
        NCDataset(ds -> ds.attrib["gate_m"], joinpath(run, "cape_$gate.nc"))
    end
    shelf = read_cross_shelf(run, "shelf", stops, south, north)
    outer = read_cross_shelf(run, "outer", stops, south, north)
    upstream = read_alongshore(run, "south", stops, shelf.x)
    downstream = read_alongshore(run, "north", stops, shelf.x)
    volume, dye = read_storage(run, edges, shelf.x, south, north)
    moments = read_wake_moments(run, stops)
    windows = vcat([1:length(stops)], [i:i for i in eachindex(stops)])
    return map(windows) do use
        first_day = edges[first(use)]
        last_day = stops[last(use)]
        duration = (last_day - first_day) * DAY
        near = gate_flux(shelf, use)
        far = gate_flux(outer, use)
        volume_tendency = (volume[last(use) + 1] - volume[first(use)]) / duration
        dye_tendency = (dye[last(use) + 1] - dye[first(use)]) / duration
        q_south = mean(upstream.volume[use])
        q_north = mean(downstream.volume[use])
        row = (; first_day, last_day, shelf_km=shelf.x / 1000, outer_km=outer.x / 1000,
               volume_mSv=near.volume / 1000, outer_volume_mSv=far.volume / 1000,
               shelf_dye_mSv=near.total / 1000, shelf_eddy_dye_mSv=near.eddy / 1000,
               outer_dye_mSv=far.total / 1000, outer_eddy_dye_mSv=far.eddy / 1000,
               volume_residual_mSv=(q_south - q_north - near.volume - volume_tendency) / 1000,
               dye_residual_mSv=(mean(upstream.dye[use]) - mean(downstream.dye[use]) -
                                 near.total - dye_tendency) / 1000,
               wake_EKE_m2_s2=wake_eke(moments, use))
        all(isfinite, values(row)) || error("Non-finite diagnostic in $run on days $(first_day)–$(last_day)")
        return row
    end
end

function cape_run_directory(root, label)
    matches = [directory for (directory, _, files) in walkdir(root)
               if endswith(basename(directory), "_$label") && "cape_shelf.nc" in files]
    length(matches) == 1 || error("Expected one finished run for $label under $root, found $(length(matches)).")
    return only(matches)
end

function paired_rows(label, shoal, cape)
    coordinate_names = (:first_day, :last_day, :shelf_km, :outer_km)
    map(zip(shoal, cape)) do (a, b)
        coordinates = NamedTuple{coordinate_names}(map(key -> a[key], coordinate_names))
        all(key -> a[key] == b[key], coordinate_names) || error("Mismatched gates or windows for $label")
        values = (; (key => a[key] - b[key] for key in keys(a) if key ∉ coordinate_names)...)
        return (; run=label, coordinates..., values...)
    end
end

function print_transport_row(label, row)
    @printf("  %-13s %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f %12.3e\n",
            label, row.volume_mSv, row.shelf_dye_mSv, row.shelf_eddy_dye_mSv,
            row.outer_volume_mSv, row.outer_dye_mSv, row.outer_eddy_dye_mSv, row.wake_EKE_m2_s2)
end

function main(args)
    usage = "Usage: check_cape_export.jl SWEEP_OUTPUT [--dx METRES]"
    dx = nothing
    if length(args) >= 2 && args[end-1] == "--dx"
        dx = tryparse(Float64, args[end])
        isnothing(dx) && error(usage)
        args = args[1:end-2]
    end
    length(args) == 1 && !startswith(only(args), "--") || error(usage)
    root = abspath(only(args))
    isdir(root) || error("Sweep output directory not found: $root")
    runs = TOML.parsefile(CAPE_TABLE)["runs"]
    if !isnothing(dx)
        runs = filter(run -> run["dx"] == dx, runs)
        isempty(runs) && error("No cape export pairs at dx = $dx m.")
    end
    labels = [run["run_label"] for run in runs]
    duration = only(unique(run["sim_days"] for run in runs))
    last_day = floor(Int, duration / WINDOW_DAYS) * WINDOW_DAYS
    first_day = last_day - 2 * WINDOW_DAYS
    first_day >= 0 || error("The cape sweep needs at least two complete averaging windows.")
    edges = first_day:WINDOW_DAYS:last_day
    directories = Dict(label => cape_run_directory(root, label) for label in labels)
    summaries = Dict(label => summarize_run(directories[label], edges) for label in labels)
    println("Positive transport is offshore. Transport in mSv, wake EKE in m²/s².")
    differences = Dict{String, NamedTuple}()
    for (shoal, cape) in zip(labels[1:2:end], labels[2:2:end])
        paired = paired_rows(replace(shoal, "_shoal" => "_difference"), summaries[shoal], summaries[cape])
        p = first(paired)
        differences[p.run] = p
        a, b = first(summaries[shoal]), first(summaries[cape])
        residual = max(abs(a.volume_residual_mSv), abs(b.volume_residual_mSv))
        dye_residual = max(abs(a.dye_residual_mSv), abs(b.dye_residual_mSv))
        println("\n", p.run)
        @printf("  %-13s %29s %29s %12s\n", "", @sprintf("%.0f km", p.shelf_km), @sprintf("%.0f km", p.outer_km), "")
        @printf("  %-13s %9s %9s %9s %9s %9s %9s %12s\n",
                "Days / case", "Volume", "Dye", "Eddy dye", "Volume", "Dye", "Eddy dye", "Wake EKE")
        for (a_window, b_window, delta) in zip(summaries[shoal], summaries[cape], paired)
            println("  Days $(delta.first_day)–$(delta.last_day)")
            print_transport_row("Shoal", a_window)
            print_transport_row("Cape only", b_window)
            print_transport_row("Difference", delta)
        end
        @printf("  Pooled max absolute shelf-budget residuals: volume %.3g mSv, dye %.3g mSv\n", residual, dye_residual)
        if residual >= abs(p.volume_mSv)
            println("  Volume residual is at least as large as the paired shelf-break signal.")
        end
        if dye_residual >= abs(p.shelf_dye_mSv)
            @printf("  Dye budget mismatch (up to %.3f mSv) is at least as large as the paired shelf-break signal.\n", dye_residual)
        end
    end
    coarse = get(differences, "DSX_summer_250_difference", nothing)
    fine = get(differences, "DSX_summer_125_difference", nothing)
    if !isnothing(coarse) && !isnothing(fine)
        @printf("125 m minus 250 m in the summer paired effect: ΔQ=%+.3f  Δdye=%+.3f  Δouter dye=%+.3f  ΔEKE=%+.3e\n",
                fine.volume_mSv - coarse.volume_mSv, fine.shelf_dye_mSv - coarse.shelf_dye_mSv,
                fine.outer_dye_mSv - coarse.outer_dye_mSv, fine.wake_EKE_m2_s2 - coarse.wake_EKE_m2_s2)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
