# Paper figures (tools/paper)

Figure scripts for the paper sweep (`src/sweep/params_paper_sweep.toml`). Each
figure is its own MATLAB function and its own shell script. You can re-order,
fix or rerun one without touching the others.

## Running

From the repo root on a Derecho or Casper login node:

```bash
bash tools/paper/run_paper_figs.sh [cluster]       # every figure (default cluster: paper_unified; earlier: paper_sweep_main, paper_sweep, paper_sweep2)
bash tools/paper/run_pf_<name>.sh [cluster]        # one figure
REFRESH=1 bash tools/paper/run_pf_<name>.sh        # rebuild the cached run fields first
PF_ROOT=/some/sweep_output bash ...                # read output from somewhere other than scratch
PF_PDF=0 bash tools/paper/run_pf_<name>.sh         # PNG only, for quick drafts
```

Everything goes to `plots/<cluster>/`:
- `pf_<name>.png` (300 dpi), and `pdfs/pf_<name>.pdf`; the paper's figures (`S.paper_figs` in ps_style: pf_bathymetry_sweep, pf_reference_still, pf_streamfunction, pf_cross_shelf_u, pf_surface_eke, pf_transport_eke, pf_vorticity_condensed, pf_vorticity_v0, pf_sections_energy, pf_sections_energy_v0, explore_eke_theory) in `plots/<cluster>/`, every other figure in `plots/<cluster>/extra/`; every figure 1000 px wide (`S.fig_w`; the whole canvas, ~4170 px at 300 dpi), so inserted at the full text width (`\includegraphics[width=\textwidth]`, ~6.5 in in the AGU template) the 18 pt figure text prints at ~8.4 pt in all of them alike;
- `logs/pf_<name>.log`, one per figure, and `logs/run_paper_figs.log`, the suite summary;
- nothing else: the per-run cache (and steering_test's helper output) is kept in
  `sweep_output/../paper_cache/<cluster>/span<from>-<to>/` on scratch.
  `PF_SPAN="45 50"` puts the figures in `plots/<cluster>/span45-50/`.

The suite carries on past a failed figure. It ends with the list of figures to rerun.

**paper_unified** (`src/sweep/params_paper_unified.toml`) is the rerun of the paper's runs in one
configuration: Ly 200 km, the shoal at y0 = 100 km, an east wall with a 20 km band, `flow_strips`
and `wind_exterior` in every run, 80 d. It is the default cluster of every script (since 2026-12-30);
pass `paper_sweep_main` for the earlier table. Runs 15-17 are the bare shelf at tau = -0.02, +0.02,
+0.03, the wind runs' no-shoal controls (in no sweep; tools read them by label). Its maps and sums stop at x = 80 km, the band's inner edge (ps_config `Xmax`), and
the y strips are left out as for every cluster. The bare shelf (run 14) is excluded from the sweeps.
pf_sections_energy's default band follows each run's flow: north of the shoal, or south of it when
the exterior shelf current runs south (tau = -0.03).

## Figures

| script | what it shows |
| --- | --- |
| `pf_bathymetry` | not in the suite (done); the reference bottom (PS_R): a 3-D view from offshore with land and the cape in sand, and beside it the section along the shoal axis with the shoal hatched and Z_s, the tip depth, L_s and Z_sh marked. It's drawn from the sweep table, so it needs no model output. |
| `pf_plan_view` | not in the suite (done); spare: plan view of the reference bottom with the strips and every gate (needs no model output) |
| `pf_reference_still` | PS_R, last daily snapshot: surface over the x-z transect, T, S, u, v, Ro, KE (vishoals' full panel at paper fonts), a few σ₀ isopycnals |
| `pf_streamfunction` | PS_R and PS_cape: the recirculation ψ(x, y) and their difference; overturning Ψ(x, z) on the shoal axis over σ₀ (cmocean dense). The reference alone (the main suite): its recirculation and the meridional overturning of the whole shelf between the strips, Ψ(x, z) = ∫_z^0 ∫u dy dz′ (mSv), solid (clockwise) and dashed contours, about 7 steps, smoothed in x alone over 1 km ('xsmooth'), no arrows ('arrows', true adds them), over σ₀ of the alongshore-mean T and S (no shoal). Days 50-100 (the reference runs 100 days) |
| `pf_cross_shelf_u` | time-mean surface (top-cell) u for the Z_s and L_s sweeps (`'level', 'depth'`: the depth-mean ū, as `pf_cross_shelf_u_depth` in extra/); ∫ū dz against y at the shelf break and, under it, at the shoal's offshore end x = x_r + L_S (x_r = 5 km, run by run; 'x2': a number in km, or 'midshoal', x_r + L_S/2, `run_pf_cross_shelf_u_midshoal.sh`, extra/); lines red (reference), green, blue, legend top right (the old Fig. 3 layout, `ps_sweep_maps`) |
| `pf_transport_eke` | one transport (`'Q'`, default Q_sb,off) and shelf EKE against each swept parameter, one panel per sweep (as `plot_full_scatter_sweeps`) |
| `pf_equilibration_v0` (extra/) | Q_off and shelf EKE per 5-day window against time for the v0 runs, the averaging span shaded; the trends over the span in the log (`ps_gate`, cached) |
| `pf_qoff_eddy_v0` (extra/) | the offshore export at the gate split into mean flow (export of the time-mean u) and eddies (gross exchange from <uu>, u taken Gaussian, minus the mean part), and the eddy share; Gaussian check at the surface in the log |
| `pf_sections_energy` | as Zhao et al. Fig. 9, for the reference, upwelling, downwelling (while excluded, left out) and cape-only runs: band-mean (y 60–140 km) v with σ₀ contours, and below the depth-integrated C_BT (horizontal Reynolds stress × mean shear) and C_BC (⟨w′b′⟩) against x; from `ps_energy` (cached) |
| `pf_sections_energy_v0`, `_Zs`, `_Ls` (`run_pf_sections_energy_sweeps.sh`; `_v0` alone, a paper figure: `run_pf_sections_energy_v0.sh`; `_Zs`, `_Ls` in extra/) | the same for the runs of one sweep (`'sweep'`), titled with their values: v₀ = 0.1, 0.15, 0.2 m/s; Z_S = −15, −10, −5 m; L_S = 20, 30, 40 km |
| `pf_vorticity_upwelling`, `pf_vorticity_downwelling` | surface ζ/f snapshots across the wind sweep, one row (`pf_vorticity_wind`) |
| `pf_temperature_upwelling`, `pf_temperature_downwelling` | the same snapshots of surface T (`pf_vorticity_wind`, `'field', 'T'`) |
| `pf_vorticity_condensed` | the condensed version: ζ/f for no wind, upwelling τ = +0.02 and downwelling τ = −0.02 N m⁻² (`'sign', 'pair'`) |
| `pf_vorticity_v0` | the same layout for the inflow sweep: ζ/f for v0 = 0.1, 0.15, 0.2 m s⁻¹, no wind (`'sign', 'v0'`) |
| `pf_surface_eke`, `pf_surface_eke_log` | surface EKE for the bathymetry sweeps, on linear and log scales (`ps_sweep_maps` layout) |
| `pf_theory`, `_measured`, `_eq8`, `_shear` (and `_wake` versions) | model against theory as Zhao et al., three panels: √EKE (shelf mean, or the wake box x < 47.5 km, y0 … y0 + 40 km); the flank-gate Q_s against Q_s,pred + Q_Ek,b; the shelf-break Q_sb,off against Q_s,pred + Q_Ek + Q_eddy. One figure per EKE theory: Eq. 7 with the steering, measured or Eq. 8 APE, or the shear scaling C_sh v0² δ. The log (from `ps_theory`) has the fits, the transport budget per run and C_BT, C_BC per run |
| `pf_scaling_transport`, `pf_scaling_energy` (and `_wake`), from `pf_scalings` | the scalings that work, from the `ps_theory` table. Transport: flank Q_s against Q_s,pred (no Ekman term); the share Q_sb,off/Q_s against the gap from the obstacle's tip to the shelf break in L_d, with the fit A exp(−k gap/L_d) over the no-wind, no-slip runs; Q_sb,off against Q_s,pred A exp(−k gap/L_d). Energy: C_BC against C_BT per run (log-log); EKE against the flushing balance ρ0 H0 EKE = C_fl (C_BT + C_BC) L / v0. The log has the fits and the per-run tables |
| `pf_energy_cycle` | the shelf's Lorenz energy cycle (MAPE, EAPE, MKE, EKE; C_PE, C_BC, C_BT, C_M and the wind's work) for no wind, downwelling and upwelling at τ = ∓0.02 N m⁻²: shelf means, arrow widths ∝ the conversions; the log has each box's net source |
| `pf_conversion_overlap` (and `_2d`, `_drape`) | where the conversions to EKE happen in the reference run: the whole water column in 3-D (`ps_energy_3d`, the local C_BC and C_BT at every level), two stacked panels (C_BC above, C_BT below), each field itself (not smoothed, no threshold) as points on a subsampled grid ('stride', [6 6 2] cells), coloured on one two-way scale (balance, ± the 99th percentile of \|C\|) and see-through by \|C\|, one colorbar; over the sand bottom. `_drape`/`_2d`: the depth-integrated conversions on the bottom or in plan view |
| `pf_conversion_sweep` (and `_fraction`; extra/) | `pf_conversion_overlap`'s plan view for twelve runs, 2 × 6 maps spaced as pf_reference_still: Z_S and L_S sweeps on top, v₀ sweep and no wind / upwelling / downwelling (\|τ\| = 0.02) below; depth-integrated C_BC red, C_BT blue, purple where both, one scale (99th percentile of the positive values over all twelve), lines at 0.25 of it, the two-way key at the right. The log has each run's shelf means and overlap shares. `_fraction` ('view', 'fraction'): the baroclinic share C_BC⁺ / (C_BC⁺ + C_BT⁺) (positive parts), 0–100 % on balance (red baroclinic, blue barotropic, white equal), where C_BC⁺ + C_BT⁺ > 0.1 of the scale, gray elsewhere |
| `pf_pv_3d` (and `_vertical`) | the reference run's time-mean potential vorticity in 3-D (`ps_pv_3d`, from the time_avg_3d means at every level), drawn over `pf_conversion_overlap`'s sand bottom (`ps_volume3d`): the anomaly against the resting ocean, (q − f N²(z)) / f N₀², volume-rendered as five nested see-through surfaces per sign coloured on balance and more opaque the stronger, clear below 0.25 of one scale, with a horizontal colorbar bottom-left, a gridded box and a perspective view from offshore ('style', 'surfaces': one red and one blue surface, as before); Ertel PV, or its vertical part (f + ζ) b_z. The log has the shares of the shelf water in each and where f q < 0 |
| `explore_froude` (own script, not in the suite) | the reference run's densimetric Froude number: the mode-1 internal wave speed c₁ = (1/π)∫N dz from the time-mean stratification, and Fr = \|u\| / c₁ for the time-mean depth-mean flow and for the rms speed (mean + eddies), on a log scale centred on 1 with Fr = 1 contoured. The log has the median c₁ and the share of the shelf with Fr > 1 |
| `explore_wind_interior` (own script, not in the suite) | the wind runs' depth-mean v (last 30 days, y 70–110 km) against the drag-balanced exterior current the wind_exterior boundaries impose (C_d v\|v\| = C_d v_jet\|v_jet\| + τ/ρ₀), for the east-boundary tests and the paper's Wp02, Wm02 (ends held to the no-wind jet); box means in the log |
| `pf_froude_sweep` (own script, `run_pf_froude_sweep.sh`; extra/) | Fr = \|ū\| / c₁ of the time-mean depth-mean flow (as explore_froude's 'Mean flow', `ps_froude`) for each run of the Z_S and L_S sweeps, in one row of six maps (as pf_reference_still's top panels; Z_S, then L_S): log scale centred on 1, Fr = 1 black, c₁ < 5 mm/s blanked. The log has each run's share of the shelf with Fr > 1 |
| `pf_upwelling` | not in the suite (not used); surface ΔT against the inflow, and w with isotherms on the shoal axis |
| `pf_friction` | Q_s against z_0; the leak against C_d u_b² L_s / f; u_b and C_d; shelf EKE |

Time means are over days 50–80 (`'span'`): runs are 80 days, and the eddy
field (C_BC, EKE) is still building until about day 50 (shelf_ref runs 10
and 11, 100 days at 500 and 250 m). EKE is rebuilt over the whole span from
the window means of uu and vv, so this is the same as one 30-day average. A
run shorter than the span uses its own last 30 days.

## Shared pieces

- **`ps_config`:** the cluster, span, strips and `Xmax`, plus the sweep groups and their cape-only twins. Edit the sweep groups here. The Z_sh runs are not in any sweep (Z_sh is fixed in the paper). Settings by cluster: for `paper_sweep`, `Xmax` is 90 km and `'exclude'` leaves out the downwelling wind runs (east-boundary front). For `paper_sweep2` (`src/sweep/params_paper_sweep2.toml`, fixed boundaries), `Xmax` is 55 km (the east strip starts there), nothing is excluded, the wind sweep adds τ = ±0.05 with cape twins, and the suite adds `pf_vorticity_downwelling`.
- **`ps_bottom`:** a run's bottom parameters from the sweep table, for `capeprofile_bottom`.
- **`ps_run`:** finds a run and reads its parameters, from the metadata with the TOML as fallback.
- **`ps_fields`:** reads a run's windows once and caches the maps, the shoal-axis section and the gate metrics.
- **`ps_style`, `ps_axes`, `ps_map`, `ps_save`:** the look, matched to vishoals:
  - cmocean colormaps: thermal (T), haline (S), balance (signed fields);
  - pmkmp swtth for KE and EKE;
  - fonts 14 (axes) and 16 bold (labels and titles);
  - land grey.

## Adding a figure

1. Write `pf_<name>.m` taking `varargin`, passed to `ps_config`. Get fields from `ps_fields` and finish with `ps_save(f, c, 'pf_<name>', S)`.
2. Copy any `run_pf_*.sh` to `run_pf_<name>.sh` and change the call.
3. Add `pf_<name>` to `FIGS` in `run_paper_figs.sh`, at the place you want it in the order.

Panel letters are not drawn: they are added by hand (`ps_axes` ignores `'letter'`).
