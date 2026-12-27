function S = ps_style()
% S = ps_style()   the paper figures' look, matched to vishoals_still.m
%
% Fonts: one size, S.fs = 18 (vishoals' largest), for ticks, labels (bold),
% titles (bold), colorbars, annotations, legends and contour labels.
% Boxes on, line width 0.8, black axes. Land and immersed cells gray
% [0.9 0.9 0.9] as vishoals' XZ panels. Colormaps as vishoals: cmocean
% 'thermal' (T), 'haline' (S), 'balance' (u, v, w, Ro, streamfunctions,
% anomalies), pmkmp 'swtth' (KE, EKE), and cmocean 'deep' for depth.
% Without the toolboxes (off the HPC) they fall back to MATLAB maps.
% Sweep members are coloured along cmocean 'thermal' (S.seq(n)), the
% reference run PS_R in black, cape-only twins dashed and open.

S.fs = 18;                          % THE font size of every paper figure: change it here
S.fs_ax = S.fs; S.fs_lab = S.fs; S.fs_title = S.fs; S.fs_cb = S.fs; S.fs_letter = S.fs;
S.fs_text = S.fs;                   % annotations, legends
S.fs_small = S.fs;                  % contour labels, crowded legends: 18 too (2026-12-20)
S.lw_box = 0.8; S.lw = 1.8; S.ms = 8;
S.lw_iso = 1.5;                     % isopycnals (vishoals' were 0.5-0.6; thicker for print, 2026-12-22)
S.lw_cont = 1.2;                    % streamlines and other contour lines
S.lw_line = 2.4;                    % line plots of profiles and conversions
S.fs_clabel = 14;                   % contour labels (inline; 18 crowds the panels)
S.land = [0.9 0.9 0.9];
S.sand = [0.87 0.78 0.60];         % land in the bathymetry figures
S.sand_dark = [0.66 0.55 0.38];    % its cut faces
S.shoal = [0.90 0.40 0.05];        % the shoal, hatched
S.iso = [0.35 0.35 0.35];           % isobaths
% few, thick isobaths (the sweep maps and wind maps, ps_map 'shoal_iso', 2026-12-25):
% every 5 m to 25 m over the whole map, black at 0.8 opacity, unlabelled (the shelf
% break is marked by the gate or transect line)
S.iso_shoal = 5:5:25; S.lw_iso_shoal = 1.4; S.iso_col = [0 0 0]; S.iso_alpha = 0.8;
S.lw_transect = 3.2;
S.gate = [0.15 0.15 0.15];          % gates, dashed
S.ref = [0 0 0];
S.cape = [0.45 0.45 0.45];
% One set of line colours for every figure: a run with the shoal black, solid,
% filled; its cape-only twin S.cape, dashed, open; the shoal's own part (run
% minus twin) S.shoal, squares. Transport S.col_Q (blue), EKE S.col_eke (red),
% as the earlier sweep summaries. Sweeps, wherever they share an axis:
% S.sweep_col.(key).
S.col_Q = [0 0 0.7]; S.col_eke = [0.7 0 0];
S.sweep_col = struct('Zs', [0.00 0.45 0.74], 'Ls', [0.85 0.33 0.10], 'Zsh', [0.47 0.67 0.19], ...
                     'v0', [0.49 0.18 0.56], 'z0', [0.30 0.65 0.30], 'tau', [0.64 0.08 0.18]);
% Every paper figure is S.fig_w px wide (MATLAB's 72 px per inch here), placed at
% the full text width (AGU/AMS, ~6.5 in: \includegraphics[width=\textwidth]), so
% its S.fs = 18 pt text prints at 18 * 6.5 / (S.fig_w / 72) = 8.4 pt in every
% figure alike (2026-12-25). ps_layout scales its panels to this width.
S.fig_w = 1000;
% the figures in the paper (2026-12-25); ps_save writes every other figure to
% <outdir>/extra/. Add a name here to move a figure into the paper.
S.paper_figs = {'pf_bathymetry_sweep', 'pf_reference_still', 'pf_streamfunction', ...
                'pf_cross_shelf_u', 'pf_surface_eke', 'pf_transport_eke', ...
                'pf_vorticity_condensed', 'pf_vorticity_v0', 'pf_sections_energy', 'pf_sections_energy_v0', 'explore_eke_theory'};   % the theory plot: as it is for now
S.dpi = 300;                        % render resolution of the PNGs (a 1000 px figure: ~4170 px)
S.dpi_paste = 641;                  % the resolution written in them: pasted or placed at that
                                    % resolution, a figure is (px / 641) in, 6.5 in wide
S.thermal = cmap_('thermal'); S.haline = cmap_('haline'); S.balance = cmap_('balance');
S.ke = cmap_('ke'); S.ke_w = white0_(S.ke, 0.12);   % S.ke from white at 0 (pf_surface_eke, pf_reference_still KE)
S.deep = cmap_('deep'); S.dense = cmap_('dense');
S.seq = @(n) seq_(n);
end

function m = white0_(m, frac)
% m with its first frac blended from white, so 0 is white and the low end pale
n0 = max(2, round(frac * size(m, 1)));
w = linspace(1, 0, n0)';
m(1:n0, :) = w .* [1 1 1] + (1 - w) .* m(n0, :);
end

function c = seq_(n)
m = cmap_('thermal');
if n == 1, c = m(round(0.25 * end), :); return; end
c = m(round(linspace(0.12, 0.82, n) * size(m, 1)), :);
end

function m = cmap_(name)
try
    switch name
        case 'ke', m = pmkmp(256, 'swtth');
        otherwise, m = cmocean(name, 256);
    end
catch
    switch name
        case 'thermal', m = hot(256);
        case 'haline', m = winter(256);
        case 'balance', m = diverging_();
        case 'ke', m = turbo(256);
        case 'deep', m = flipud(parula(256));
        case 'dense', m = flipud(bone(256));
    end
end
end

function m = diverging_()
t = linspace(0, 1, 128)';
b = [0.09 0.25 0.55]; r = [0.55 0.10 0.10]; w = [1 1 1];
m = [b + (w - b) .* t; w + (r - w) .* t];
end
