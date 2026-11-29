# julia --project=. tools/compare_shoal_transport.jl SWEEP_OUTPUT [OLD_RUN_OR_ARCHIVE_DIRECTORY]
using NCDatasets
using Printf
using Statistics: mean

const SECONDS_PER_DAY = 86400
const LEGACY_LABEL = "Zs5_Ls40k"
const LEGACY_ARCHIVE = "cluster_Fnnie_1_19"
const PILOT_LABELS = ("DSX_summer_250_shoal", "DSX_summer_250_cape",
                      "DSX_mixed_250_shoal", "DSX_mixed_250_cape")

function averages_file(root, label; preferred_archive=nothing)
    filename = "time_avg_3d_sweep_$label.nc"
    matches = [joinpath(directory, filename) for (directory, _, files) in walkdir(root)
               if filename in files]
    isempty(matches) && error("Could not find $filename under $root.")
    length(matches) == 1 && return only(matches)
    if !isnothing(preferred_archive)
        preferred = filter(path -> first(splitpath(relpath(path, root))) == preferred_archive, matches)
        length(preferred) == 1 && return only(preferred)
    end
    candidates = join(sort(matches), "\n  ")
    hint = label == LEGACY_LABEL ? "\nPass the intended old run or archive directory as the second argument." : ""
    error("Found multiple copies of $filename:\n  $candidates$hint")
end

function read_coordinate(ds, dimension, aliases)
    for name in (dimension, aliases...)
        haskey(ds, name) && return Float64.(ds[name][:])
    end
    error("Missing coordinate $dimension in $(NCDatasets.path(ds)).")
end

function average_section(u, index, records)
    slices = map(records) do record
        data = Float64.(coalesce.(u[index, :, :, record], 0))
        # Older files can mark immersed cells with NaN.
        replace!(data, NaN => 0.0)
    end
    return mean(slices)
end

function section_transports(section, y, z, y_min, y_max)
    iy = findall(v -> y_min <= v <= y_max, y)
    iz = findall(>=(-25), z)
    length(iy) >= 2 && !isempty(iz) || error("Section lacks the requested alongshore or upper-layer cells.")
    dy = abs(y[2] - y[1])
    dz = abs(z[2] - z[1])
    # All sweep grids here are uniform. Use identical cell areas for both
    # metrics so the paired comparison isolates clipping and depth limits.
    signed = sum(section[iy, :]) * dy * dz / 1e3
    positive_upper = sum(max.(section[iy, iz], 0.0)) * dy * dz / 1e3
    return (; signed, positive_upper)
end

function historical_transport(section, y, z)
    iy = findall(v -> 80e3 <= v <= 200e3, y)
    iz = findall(>=(-25), z)
    length(iy) >= 2 && !isempty(iz) || error("Legacy section lacks cells in y = 80–200 km or the upper 25 m.")
    column = vec(sum(max.(section[iy, iz], 0.0); dims=2)) .* abs(z[2] - z[1])
    # Same y quadrature and final-record clipping as calc_Q_EKE.m.
    return sum(diff(y[iy]) .* (column[1:end-1] .+ column[2:end])) / 2e3
end

function comparison_records(times, legacy)
    edges = legacy ? (last(times) - 10, last(times)) : (15.0, 20.0, 25.0)
    ids = map(edges) do day
        record = findfirst(t -> isapprox(t, day; atol=1 / SECONDS_PER_DAY, rtol=0), times)
        isnothing(record) && error("No day $day record. A complete 10-day averaging interval is required.")
        return record
    end
    all(diff(collect(ids)) .== 1) ||
        error("Expected the old run to have 10-day averages and the pilot to have five-day averages.")
    return collect(ids[2:end]), first(edges), last(edges)
end

function section_metrics(file, label; legacy=false)
    metadata = joinpath(dirname(file), "sweep_metadata_sweep_$label.nc")
    shelf = legacy ? 63.5e3 : 47e3
    default_y0 = legacy ? 100e3 : 60e3
    shelf, y0 = if isfile(metadata)
        NCDataset(metadata) do ds
            get(ds.attrib, "rise_mid", shelf), get(ds.attrib, "shoal_y0", default_y0)
        end
    else
        shelf, default_y0
    end

    return NCDataset(file) do ds
        name = haskey(ds, "u_c") ? "u_c" : "u"
        u = ds[name]
        dimensions = dimnames(u)
        ndims(u) == 4 && last(dimensions) == "time" ||
            error("Expected 3D time-averaged cross-shore velocity in $file.")
        x = read_coordinate(ds, dimensions[1], ("x_caa", "xC", "xc", "x"))
        y = read_coordinate(ds, dimensions[2], ("y_aca", "yC", "yc", "y"))
        z = read_coordinate(ds, dimensions[3], ("z_aac", "zC", "zc", "z"))
        (length(x), length(y), length(z)) == size(u)[1:3] ||
            error("Velocity and coordinate sizes differ in $file.")
        times = ds["time"][:] ./ SECONDS_PER_DAY
        records, first_day, last_day = comparison_records(times, legacy)
        ix40 = argmin(abs.(x .- 40e3))
        ixbreak = argmin(abs.(x .- shelf))
        u40 = average_section(u, ix40, records)
        ubreak = average_section(u, ixbreak, records)
        y_min, y_max = y0 - 20e3, y0 + 80e3
        at40 = section_transports(u40, y, z, y_min, y_max)
        atbreak = section_transports(ubreak, y, z, y_min, y_max)
        historical = legacy ? historical_transport(u40, y, z) : nothing
        return (; label, first_day, last_day, x40=x[ix40]/1e3, xbreak=x[ixbreak]/1e3,
                at40, atbreak, historical)
    end
end

function print_metrics(result)
    @printf("%-24s %8.2f %8.2f %10.3f %10.3f %10.3f %10.3f\n",
            result.label, result.x40, result.xbreak, result.at40.signed,
            result.at40.positive_upper, result.atbreak.signed, result.atbreak.positive_upper)
end

function print_difference(shoal, cape)
    @printf("%-24s %8.2f %8.2f %10.3f %10.3f %10.3f %10.3f\n",
            "  Shoal minus cape", shoal.x40, shoal.xbreak,
            shoal.at40.signed - cape.at40.signed,
            shoal.at40.positive_upper - cape.at40.positive_upper,
            shoal.atbreak.signed - cape.atbreak.signed,
            shoal.atbreak.positive_upper - cape.atbreak.positive_upper)
end

function main(args)
    1 <= length(args) <= 2 ||
        error("Usage: compare_shoal_transport.jl SWEEP_OUTPUT [OLD_RUN_OR_ARCHIVE_DIRECTORY]")
    root = abspath(first(args))
    legacy_file = if length(args) == 2
        averages_file(abspath(args[2]), LEGACY_LABEL)
    else
        averages_file(root, LEGACY_LABEL; preferred_archive=LEGACY_ARCHIVE)
    end
    legacy = section_metrics(legacy_file, LEGACY_LABEL; legacy=true)
    pilot = map(PILOT_LABELS) do label
        section_metrics(averages_file(root, label), label)
    end

    println("Old reference: ", legacy_file)
    println("Transport in mSv. Both metrics use y relative to the shoal centre, from −20 to +80 km.")
    println("Signed = full-depth net flux. Upper+ = offshore-only flux of the mean velocity in the top 25 m.")
    @printf("Old run days %.0f–%.0f. Pilot runs days 15–25. Sections use the nearest saved velocity slice.\n",
            legacy.first_day, legacy.last_day)
    @printf("%-24s %8s %8s %10s %10s %10s %10s\n", "Run", "x40 (km)", "xSB (km)",
            "Signed@40", "Upper+@40", "Signed@SB", "Upper+@SB")
    print_metrics(legacy)
    for (shoal, cape) in ((pilot[1], pilot[2]), (pilot[3], pilot[4]))
        print_metrics(shoal)
        print_metrics(cape)
        print_difference(shoal, cape)
    end
    @printf("\nOriginal calc_Q_EKE transport for %s (x = %.2f km, y = 80–200 km): %.3f mSv\n",
            legacy.label, legacy.x40, legacy.historical)
    println("Differences within a pilot pair hold the geometry and sampling settings fixed apart from the shoal.")
    println("Comparisons across generations also include changes in domain, boundaries, and run duration.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
