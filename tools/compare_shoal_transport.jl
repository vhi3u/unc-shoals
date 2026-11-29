# julia --project=. tools/compare_shoal_transport.jl SWEEP_OUTPUT [OLD_RUN_OR_ARCHIVE_DIRECTORY]
using NCDatasets
using Printf
using Statistics: mean

const SECONDS_PER_DAY = 86400
const LEGACY_LABEL = "Zs5_Ls40k"
const LEGACY_ARCHIVE = "cluster_Fnnie_1_19"
const PILOT_LABELS = ("DSX_summer_250_shoal", "DSX_summer_250_cape",
                      "DSX_mixed_250_shoal", "DSX_mixed_250_cape")
const ALONGSHORE_BANDS = ((label="Upstream flank", start=-20e3, stop=0.0),
                        (label="Cape lee", start=0.0, stop=25e3),
                        (label="Farther downstream", start=25e3, stop=80e3))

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

function section_transports(section, y, z, y_min, y_max; include_end=true)
    iy = findall(v -> y_min <= v && (include_end ? v <= y_max : v < y_max), y)
    iz = findall(>=(-25), z)
    length(iy) >= 2 && !isempty(iz) || error("Section lacks the requested alongshore or upper-layer cells.")
    dy = abs(y[2] - y[1])
    dz = abs(z[2] - z[1])
    # All sweep grids here are uniform. Use identical cell areas for both
    # metrics so the paired comparison isolates clipping and depth limits.
    area_to_mSv = dy * dz / 1e3
    upper = section[iy, iz]
    lower = section[iy, z .< -25]
    positive_upper = sum(max.(upper, 0.0)) * area_to_mSv
    negative_upper = sum(min.(upper, 0.0)) * area_to_mSv
    signed_lower = sum(lower) * area_to_mSv
    signed = positive_upper + negative_upper + signed_lower
    return (; signed, positive_upper, negative_upper, signed_lower)
end

function band_transports(section, y, z, y0)
    return map(ALONGSHORE_BANDS) do band
        section_transports(section, y, z, y0 + band.start, y0 + band.stop;
                           include_end=band == last(ALONGSHORE_BANDS))
    end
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
        bands = legacy ? nothing : (; at40=band_transports(u40, y, z, y0),
                                     atbreak=band_transports(ubreak, y, z, y0))
        historical = legacy ? historical_transport(u40, y, z) : nothing
        return (; label, first_day, last_day, x40=x[ix40]/1e3, xbreak=x[ixbreak]/1e3,
                at40, atbreak, bands, historical)
    end
end

function print_metrics(label, x, transport)
    @printf("%-24s %8.2f %10.3f %10.3f %10.3f %10.3f\n", label, x, transport.signed,
            transport.positive_upper, transport.negative_upper, transport.signed_lower)
end

transport_difference(shoal, cape) = (; (key => shoal[key] - cape[key] for key in keys(shoal))...)

function print_bands(shoal, cape, gate)
    @printf("%-20s %10s %10s %10s %10s\n", "Alongshore band", "ΔSigned", "ΔUpper+", "ΔUpper−", "ΔBelow")
    for (band, q_shoal, q_cape) in zip(ALONGSHORE_BANDS, shoal.bands[gate], cape.bands[gate])
        delta = transport_difference(q_shoal, q_cape)
        @printf("%-20s %10.3f %10.3f %10.3f %10.3f\n",
                band.label, delta.signed, delta.positive_upper, delta.negative_upper, delta.signed_lower)
    end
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
    println("Transport in mSv, positive offshore. Integration spans −20 to +80 km relative to the shoal centre.")
    println("Upper+ and Upper− sum offshore and onshore mean flow in the top 25 m. Below 25 m is signed.")
    @printf("Old run days %.0f–%.0f. Pilot runs days 15–25. Sections use the nearest saved velocity slice.\n",
            legacy.first_day, legacy.last_day)
    for (title, gate, x_field) in (("40 km section", :at40, :x40), ("Shelf break", :atbreak, :xbreak))
        println("\n", title)
        @printf("%-24s %8s %10s %10s %10s %10s\n", "Run", "x (km)", "Signed", "Upper+", "Upper−", "Below 25 m")
        print_metrics(legacy.label, legacy[x_field], legacy[gate])
        for (shoal, cape) in ((pilot[1], pilot[2]), (pilot[3], pilot[4]))
            q_shoal, q_cape = shoal[gate], cape[gate]
            delta = transport_difference(q_shoal, q_cape)
            print_metrics(shoal.label, shoal[x_field], q_shoal)
            print_metrics(cape.label, cape[x_field], q_cape)
            print_metrics("  Shoal minus cape", shoal[x_field], delta)
        end
        for (regime, shoal, cape) in (("Summer", pilot[1], pilot[2]), ("Mixed", pilot[3], pilot[4]))
            println("\n", regime, " shoal minus cape by alongshore band")
            print_bands(shoal, cape, gate)
        end
    end
    println("\nAlongshore bands relative to the cape tip: upstream flank −20 to 0 km, cape lee 0 to 25 km, farther downstream 25 to 80 km.")
    @printf("\nOriginal calc_Q_EKE transport for %s (x = %.2f km, y = 80–200 km): %.3f mSv\n",
            legacy.label, legacy.x40, legacy.historical)
    println("Differences within a pilot pair hold the geometry and sampling settings fixed apart from the shoal.")
    println("Comparisons across generations also include changes in domain, boundaries, and run duration.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
