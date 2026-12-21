# tools/ — MATLAB analysis and plotting

**This directory is the single source of truth for all visualization code.**

It was created in Nov 2026 by merging two copies that had drifted apart:

- `~/Documents/v_ocean/vnmain/matlabvis` (laptop) — where `.m` analysis code was authored
- `/glade/work/nguyen/unc-shoals/tools` (Casper) — where `run_*.sh` launchers were written

Neither contained the other. The laptop had 12 of 50 runners; the cluster was
missing the most recent `.m` edits. Reconciling them took a full checksum diff.

## Workflow — do this

```
edit in  unc-shoals/tools/   →   git commit   →   git push
                                                      ↓
                        on Casper:  cd /glade/work/nguyen/unc-shoals && git pull
```

## Do NOT do this

**Never `scp` into `tools/` on Casper.** That is what caused the drift. Anything
scp'd is invisible to git, gets clobbered by the next `git pull`, and has to be
hand-reconciled. Edit locally, commit, pull.

The old `vnmain/matlabvis` directory is superseded. Do not edit there.

## Running MATLAB analysis on Casper or Derecho

```bash
cd /glade/work/nguyen/unc-shoals/tools
./run_vishoals.sh <run_tag> [cluster_name]
```

The MATLAB runners use `load_matlab.sh` to detect the cluster and load
`ncarenv/24.12` and `matlab/R2024b` on either system. To load the same environment in an
interactive shell, run `source ./load_matlab.sh` from `tools/`.

### MP4 conversion

Vishoals converts its AVI output to MP4 automatically. The shared converter
tries an FFmpeg executable on PATH or in the module system, then uses the
FFmpeg binary bundled with the Julia project's existing Plots dependency.
From the repository root, run the same converter to process all existing
AVIs in `animations/` without rerendering. Pass filenames to select specific
AVIs and set `KEEP_AVI=1` to retain the originals after conversion.

```sh
./tools/convert_avi_to_mp4.sh
```

## Third-party toolboxes — not in git

`gsw_matlab_v3_06_16/`, `cmocean/` and `pmkmp/` are gitignored. Use the
shared GLADE checkout with the toolboxes installed under `tools/` on either
cluster, or install them for a new checkout.

## Known issues

- **Stale cluster defaults.** 19 runners still default to `cluster13_111_117`,
  `cluster10_81_89` or `cluster_Cnnie_1_15`. The current sweep is
  `cluster_Fnnie_1_19` (= `src/sweep/params_HsLs.toml`, runs 1-19). Running one
  of those 19 with no argument silently plots months-old data. Always pass the
  cluster name explicitly until the defaults are swept.
- **9 legacy `.m` files** (`make_*_gif.m`, `visxy.m`, `visxz.m`, `zavg.m`) write
  to hardcoded `/Users/victornguyen/...` paths and cannot run on Casper. They
  predate `vishoals.m` and are probably safe to delete.
- Eight runners previously had `addpath('/glade/work/nguyen/vnmain/matlabvis')`,
  a path that never existed on Casper. Removed; the addpath was always a no-op.

## Paper figures → scripts

| Figure | Script |
|---|---|
| animation | `vishoals.m` / `run_vishoals.sh` |
| still frame (last day) | `vishoals_still.m`, `vishoals_still_bulk.m` |
| overturning + recirculation | `vis_overturning_recirc.m` |
| cross-shelf transport | `vis_offshore_3panel.m` |
| sweep scatter (Hs, Ls) | `plot_full_scatter_sweeps.m` |
| surface vorticity vs wind | `vishoals_vort_wind.m` |
| surface EKE sweeps (+log) | `vis_eke_sweeps.m` |
| model vs theory | `plot_theory_vs_model.m`, `calc_Q_EKE.m` |
| shoal vs cape-only offshore transport (cape runs) | `cape_transport.m` / `run_cape_transport.sh` |

## Diamond Shoals export experiment

`src/sweep/params_cape_export.toml` runs three no-wind pairs for 25 days. The first two
hold summer stratification fixed and vary horizontal spacing (250 and 125 m).
The third repeats the 250 m pair with homogeneous temperature and salinity.
Each pair keeps the cape, forcing, and outflow sponge fixed while removing
the shoal from one run.

The PBS script loads Derecho's Julia 1.11.2 module. From the Derecho
checkout, verify that its active project loads Oceananigans 0.118 before
starting the array.

```sh
module --force purge
module load ncarenv/24.12 julia/1.11.2
julia --project=. -e 'using Oceananigans; println(pkgversion(Oceananigans))'
qsub src/sweep/submit_cape_export_derecho.pbs.template
```

This sweep and its job script need the older model code: check out the git tag
`pre-cleanup-2026-12-20` first. The current model runs `src/sweep/params_shelf_ref.toml`.

To preview a run, open MATLAB from the checkout with the `cmocean` toolbox on
the path. This example shows cross-shore velocity and relative vorticity
alongside temperature and salinity. Change the label and numbered output
directory together for each run. Output is saved every six simulated hours.

```matlab
addpath(genpath('tools'));
tag = 'sweep_DSX_summer_250_shoal';
data = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output/sweep_001_DSX_summer_250_shoal';
vishoals(tag, 'datadir', data, 'outdir', 'animations', 'vel', 'u', ...
    'vort', 'Ro', 'isopycnals', false, 'frame_dpi', 100, ...
    'climT', [14 25], 'climS', [35.5 36.3], 'climv', [-0.1 0.1]);
vis_ke_eke(tag, 'datadir', data, 'outdir', 'animations');
```

`vis_ke_eke` plots the latest completed averaging window. To summarize the
two 250 m pairs, run:

```sh
julia --project=. tools/check_cape_export.jl \
  /glade/derecho/scratch/nguyen/unc-shoals/sweep_output --dx 250
```

Omit `--dx 250` when the 125 m pair is also complete to include the
summer resolution comparison. The summary is printed to the terminal.

The summary uses the last two complete five-day windows, days 15–20 and 20–25
for this pilot, plus their pooled average. Treat these as early wake and
transport diagnostics while the flow may still be spinning up. It reports
signed volume and tagged-water transport at 47 and 57 km, the eddy
contribution to tagged-water flux, and volume-mean EKE in the offshore wake
box (52–65 km cross-shore, 85–130 km alongshore). The dye starts at zero and
labels the inshore side of the incoming jet. Dye flux uses velocity times
face-interpolated dye, so its budget mismatch also includes differences from
the model's WENO tracer flux. The shelf-box volume budget uses native face
velocities and the change in free-surface storage. Compare each mismatch
with the paired effect. Compare the paired effect across grids and time
blocks before treating its sign or size as robust.

To compare the old `Zs5_Ls40k` run with the 250 m cape pilot, use the saved
3D averages. The comparison splits full-depth volume transport into
offshore and onshore flow in the upper 25 m and signed flow below 25 m,
at 40 km and at each configuration's shelf break. It uses a common
alongshore window relative to the shoal, along
with the original `calc_Q_EKE` transport for the old run. For the cape pilot,
it also prints the shoal-minus-cape differences on the upstream flank,
in the lee, and farther downstream. It writes no files.

```sh
julia --project=. tools/compare_shoal_transport.jl \
  /glade/derecho/scratch/nguyen/unc-shoals/sweep_output
```

If there are duplicate copies of the old run, the comparison uses the
original Hs/Ls sweep archive, `cluster_Fnnie_1_19`, when it holds a single
match. To select a different copy, pass its run or archive directory as the
second argument. The comparison prints which reference file it used.
