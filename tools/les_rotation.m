function T = les_rotation(runs, varargin)
% T = les_rotation(runs, ...)
%
% Cyclonic against anticyclonic flow past the real Diamond Shoals, from the
% LES (src/les_diamond_real.jl, with the Oceanostics diagnostics of
% src/les_diagnostics.jl), in the terms of Chor & Wenegrat (2025, JPO):
%
%   maps (their Figs. 3, 5, 6), at the mid-shelf level, one column per run:
%     Ro / Ro_h       snapshot at the last slice; Ro = zeta / f, > 0 cyclonic
%                     whatever the sign of f; their colour range +-10
%     q / (N^2 f)     Ertel PV, snapshot, unfiltered (ambient = 1; < 0 is
%                     where centrifugal/symmetric instability can grow);
%                     their range +-4
%     int eps_k dz    the time-mean KE dissipation rate, depth-integrated
%   along the flow (their Fig. 7): the x- and z-integrated time-mean
%     eps_k = 2 nu S_ij S_ij                    KE dissipation
%     eps_p = chi_b / (2 N^2) = kappa |grad b|^2 / N^2   buoyancy mixing (their Eq. 10)
%   against distance downstream of the cape tip, in headland lengths L
%   bulk (their Fig. 8 and Appendix A), over the statistics windows and the
%   domain outside the sponge (y > 0.1 Ly):
%     K, P          volume integrals of eps_k and eps_p (m^5 s^-3, model units)
%     K/(V^3 L H)   the same normalised by the external scales (eps ~ V^3/L
%                   over an L x L x H volume: OUR normalisation, for comparing
%                   the two runs; the acyc/cyc ratio is the result)
%     P/(P+K)       the share of the dissipated energy that goes to mixing
%     q < 0         share of the wet mid-shelf section with negative
%                   time-mean PV
%     dz / L_O      vertical spacing over the Ozmidov scale
%                   L_O = 2 pi (<eps_k> / N^3)^(1/2), <eps_k> the mean over
%                   turbulent cells (eps_k > 'eps_turb'); Chor & Wenegrat
%                   count a run resolved when dz / L_O <= 1 (Khani 2018)
%   windows along the flow ('upstream' flank, 'wake' past the tip, 'far'
%     wake beyond it, and all), each split into turbulent cells (time-mean
%     eps_k > 'eps_turb', as for L_O) and quiet ones:
%     K, P          integrals over the window, / (V^3 L H)
%     P turb        share of the window's mixing in turbulent cells
%     Gamma         mixing efficiency P/K, turbulent and quiet cells apart.
%                   Shear turbulence gives ~0.2; far above it in quiet
%                   cells is the closure diffusing sharp stratification,
%                   not overturning. (No upstream baseline is subtracted:
%                   between the sponge and the tip is the cape's own flank.)
%   bottom boundary layer (the lowest 'bbl' m), on the shelf slope, upstream
%     and beyond the wake:
%     Ub / (C_d V^2/|f|)   time-mean upslope transport in the layer, relative
%                   to the interior above it, over the Ekman scale. Cyclonic wall shear turns it toward the
%                   coast (upslope): dense water carried up restratifies the
%                   layer (Ekman arrest). Anticyclonic: downslope, light
%                   water under dense, a mixed or convective, low-PV layer.
%     N2b / N^2     layer stratification (> 1 restratified, < 0 convective)
%     K, P in BBL   share of the region's dissipation and mixing in it
%
% runs: run names (folders under the LES output root), default the rotation
% pair. All in MODEL units (the LES is scaled: see its metadata, lambda, mu).
%   les_rotation({'LES2p_DS_summer_S0_f2_cyc', 'LES2p_DS_summer_S0_f2_acyc'})
%
% Options:
%   'root'      LES output root (default: derecho scratch, or ../les_output)
%   'stats'     first advective period of the statistics (default 10: the
%               runs spin up for 10 T_adv); 3D windows ending after it are used
%   'eps_turb'  turbulent-cell threshold for L_O, m^2 s^-3 (default
%               0.02 V^3/L, Chor & Wenegrat's 1e-10 in their units, scaled)
%   'name'      figure name (default: the run names joined)
%   'upstream'  upstream-flank window, in L from the tip (default [-4 -1])
%   'wake'      wake window, in L from the tip (default [0 2])
%   'far'       end of the far-wake window (default 8 L)
%   'bbl'       bottom-layer thickness, m (default 2 dz_top: 4 m at f2)
%   'slope_min' |grad h| for a column to count as slope (default 0.005)
%
% Returns a table, one row per run (prints it), and writes
% animations/les_rotation_maps_<name>.png, les_rotation_bbl_<name>.png and
% les_rotation_<name>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/les';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'les_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'stats', 10);
addParameter(ip, 'eps_turb', []);
addParameter(ip, 'name', '');
addParameter(ip, 'upstream', [-4 -1]);
addParameter(ip, 'wake', [0 2]);
addParameter(ip, 'far', 8);
addParameter(ip, 'bbl', []);
addParameter(ip, 'slope_min', 0.005);
parse(ip, varargin{:});
o = ip.Results;
if nargin < 1 || isempty(runs), runs = {'LES2p_DS_summer_S0_f2_cyc', 'LES2p_DS_summer_S0_f2_acyc'}; end
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
n = numel(runs);

R = cell(n, 1);
for k = 1:n
    d = runs{k};
    if ~isfolder(d), d = fullfile(o.root, runs{k}); end
    if ~isfolder(d), error('les_rotation: no LES run %s under %s', runs{k}, o.root); end
    R{k} = one_run_(d, o);
end

% ── table ────────────────────────────────────────────────────────────────
lab = cellfun(@(r) r.label, R, 'UniformOutput', false);
col = @(f) cellfun(f, R);
T = table(cellfun(@(r) string(r.rotation), R), col(@(r) r.f), col(@(r) r.K), col(@(r) r.P), col(@(r) r.Kn), col(@(r) r.Pn), ...
          col(@(r) r.P / (r.P + r.K)), col(@(r) r.qneg), col(@(r) r.qmin), col(@(r) r.LO), col(@(r) r.dz / r.LO), ...
          col(@(r) r.win(2).K), col(@(r) r.win(2).P), col(@(r) r.win(3).K), col(@(r) r.win(3).P), ...
          col(@(r) r.win(4).Pt / r.win(4).P), col(@(r) r.win(4).Pt / r.win(4).Kt), col(@(r) r.win(4).Pq / r.win(4).Kq), ...
          col(@(r) r.bl(1).Ub), col(@(r) r.bl(1).N2b), col(@(r) r.bl(1).Pbbl), ...
          col(@(r) r.bl(2).Ub), col(@(r) r.bl(2).N2b), col(@(r) r.bl(2).Pbbl), ...
          'RowNames', matlab.lang.makeUniqueStrings(lab), ...
          'VariableNames', {'rotation', 'f', 'K', 'P', 'K_norm', 'P_norm', 'mix_share', 'q_neg', 'q_min', 'L_O', 'dz_over_LO', ...
                            'K_wake', 'P_wake', 'K_far', 'P_far', 'P_turb_share', 'Gamma_turb', 'Gamma_quiet', 'Ub_up', 'N2b_up', 'Pbbl_up', 'Ub_far', 'N2b_far', 'Pbbl_far'});
r1 = R{1};
fprintf('\nLES %s: Ro_h = %.3f, Fr_h = %.3f, S_h = %.2f; V = %.2f m/s, L = %.0f m, H = %.0f m, N = %.2e s^-1 (model units)\n', ...
        r1.config, r1.Ro_h, r1.Fr_h, r1.S_h, r1.V, r1.L, r1.H, r1.N);
fprintf('Statistics: 3D windows ending after %g T_adv; volume y > %.0f m (outside the sponge)\n\n', o.stats, 0.1 * r1.Ly);
fprintf('%-30s %13s %10s %10s %9s %9s %8s %8s %8s %8s %8s\n', 'run', 'rotation', 'K', 'P', 'K/V3LH', 'P/V3LH', ...
        'P/(P+K)', 'q<0', 'min q', 'L_O (m)', 'dz/L_O');
fprintf('%s\n', repmat('-', 1, 128));
for k = 1:n
    r = R{k};
    fprintf('%-30s %13s %10.3e %10.3e %9.3f %9.4f %8.3f %7.1f%% %8.2f %8.2f %8.2f\n', r.label, r.rotation, r.K, r.P, ...
            r.Kn, r.Pn, r.P / (r.P + r.K), 100 * r.qneg, r.qmin, r.LO, r.dz / r.LO);
end
fprintf(['\nK, P: volume integrals of the time-mean eps_k and eps_p (m^5 s^-3). K/V3LH: normalised by V^3 L H (ours).\n' ...
         'q<0, min q: time-mean q / (N^2 f) at mid-shelf (ambient 1). dz/L_O <= 1: turbulence resolved (Khani 2018).\n']);
ic = find(strcmp(cellfun(@(r) r.rotation, R, 'UniformOutput', false), 'cyclonic'), 1);
ia = find(strcmp(cellfun(@(r) r.rotation, R, 'UniformOutput', false), 'anticyclonic'), 1);
if ~isempty(ic) && ~isempty(ia)
    fprintf('\nAnticyclonic / cyclonic: dissipation K x %.2f, mixing P x %.2f, mixing share %.3f vs %.3f\n', ...
            R{ia}.K / R{ic}.K, R{ia}.P / R{ic}.P, R{ia}.P / (R{ia}.P + R{ia}.K), R{ic}.P / (R{ic}.P + R{ic}.K));
    fprintf('(Chor & Wenegrat, Appendix B: cyclonic headlands dissipate and mix less, the gap growing with S_h.)\n');
end

% windows, turbulent and quiet cells apart
fprintf(['\nAlong the flow, turbulent cells (time-mean eps_k > %.1e m^2 s^-3) and quiet ones apart.\n' ...
         'Windows in L from the tip: upstream %g to %g, wake %g to %g, far wake %g to %g. K, P / (V^3 L H).\n\n'], ...
        R{1}.epsthr, o.upstream, o.wake, o.wake(2), o.far);
fprintf('%-30s %10s %8s %8s %8s %8s %8s %9s %9s\n', 'run', 'window', 'K', 'P', 'vol turb', 'K turb', 'P turb', ...
        'Gamma t', 'Gamma q');
fprintf('%s\n', repmat('-', 1, 106));
for k = 1:n
    r = R{k};
    for g = 1:numel(r.win)
        w = r.win(g);
        fprintf('%-30s %10s %8.3f %8.3f %7.1f%% %7.1f%% %7.1f%% %9.2f %9.2f\n', r.label, r.winname{g}, w.K, w.P, ...
                100 * w.vturb, 100 * w.Kt / w.K, 100 * w.Pt / w.P, w.Pt / w.Kt, w.Pq / w.Kq);
    end
end
fprintf(['vol turb: share of the window''s volume that is turbulent. K turb, P turb: share of K and P there.\n' ...
         'Gamma t, Gamma q: mixing efficiency P/K in turbulent and in quiet cells (shear turbulence ~0.2).\n']);
if ~isempty(ic) && ~isempty(ia)
    fprintf('\nAnticyclonic / cyclonic by window:  %-10s %8s %8s %10s %10s\n', 'window', 'K', 'P', 'K turb', 'P turb');
    for g = 1:numel(R{ia}.win)
        a = R{ia}.win(g); c = R{ic}.win(g);
        fprintf('%35s %-10s %8.2f %8.2f %10.2f %10.2f\n', '', R{ia}.winname{g}, a.K / c.K, a.P / c.P, a.Kt / c.Kt, a.Pt / c.Pt);
    end
end

% bottom boundary layer
fprintf(['\nBottom boundary layer: the lowest %.1f m, time mean, on the shelf slope (|grad h| > %g),\n' ...
         'upstream (%g to %g L) and beyond the wake (%g to %g L).\n\n'], R{1}.delta, o.slope_min, o.upstream, o.wake(2), o.far);
fprintf('%-30s %13s %10s %10s %10s %10s %10s %10s\n', 'run', 'region', 'Ub/UEk', 'N2b/N2', 'N2b<0', ...
        'K in BBL', 'P in BBL', 'P/area');
fprintf('%s\n', repmat('-', 1, 118));
for k = 1:n
    r = R{k};
    nm = {'upstream', 'far wake'};
    for g = 1:2
        b = r.bl(g);
        fprintf('%-30s %13s %10.2f %10.2f %9.1f%% %9.1f%% %9.1f%% %10.4f\n', r.label, nm{g}, b.Ub, b.N2b, 100 * b.N2neg, ...
                100 * b.Kbbl, 100 * b.Pbbl, b.Pcol);
    end
end
fprintf(['Ub/UEk: median upslope bottom-layer transport (relative to the interior above) over C_d V^2 / |f| (%.2e m^2/s here). N2b/N2: median\n' ...
         'bottom-layer stratification over the ambient (> 1 restratified, ~0 mixed, < 0 convective); N2b<0: share\n' ...
         'of slope columns convective. K, P in BBL: share of the region''s dissipation and mixing in the layer.\n' ...
         'P/area: mixing per unit bed area over V^3 H / L.\n' ...
         'Expected from Ekman: cyclonic wall shear turns the bottom transport toward the coast (upslope,\n' ...
         'Ub > 0): dense water carried up restratifies the layer. Anticyclonic: downslope (Ub < 0), light\n' ...
         'water carried under dense, a mixed or convective layer with low PV.\n'], R{1}.CdUEk);
fprintf('\n');

% ── maps ─────────────────────────────────────────────────────────────────
if isempty(o.name)
    o.name = strjoin(lab', '__');
    if numel(o.name) > 120, o.name = o.name(1:120); end
end
outdir = fullfile(here, '..', 'animations');
if ~isfolder(outdir), mkdir(outdir); end
rows = {struct('key', 'Ron', 'grid', 's', 'clim', [-10 10], 'cmap', diverging_(), 'cb', 'Ro / Ro_h', ...
               'ttl', 'vertical vorticity, snapshot (Ro = \zeta/f > 0 cyclonic)'), ...
        struct('key', 'qn', 'grid', 's', 'clim', [-4 4], 'cmap', diverging_(), 'cb', 'q / (N^2 f)', ...
               'ttl', 'Ertel PV, snapshot (< 0: centrifugal/symmetric instability possible)'), ...
        struct('key', 'logEz', 'grid', '3', 'clim', [], 'cmap', seq_(), 'cb', 'log_{10} \int\epsilon_k dz (m^3 s^{-3})', ...
               'ttl', 'KE dissipation, time mean, depth-integrated')};
draw_maps_(R, rows, sprintf('LES %s, mid-shelf z = %.0f m (model); S_h = %.2f. Dotted: sponge edge.', r1.config, r1.zmid, r1.S_h), ...
           fullfile(outdir, ['les_rotation_maps_' o.name '.png']));
rows = {struct('key', 'Ubn', 'grid', '3', 'clim', [-3 3], 'cmap', diverging_(), 'cb', 'U_b / (C_d V^2 / |f|)', ...
               'ttl', sprintf('upslope transport in the bottom %.1f m, time mean (> 0 upslope)', r1.delta)), ...
        struct('key', 'N2bn', 'grid', '3', 'clim', [-1 3], 'cmap', diverging_(), 'cb', 'N^2_b / N^2', ...
               'ttl', 'bottom-layer stratification, time mean (1 ambient, < 0 convective)'), ...
        struct('key', 'logPz', 'grid', '3', 'clim', [], 'cmap', seq_(), 'cb', 'log_{10} \int\epsilon_p dz (m^3 s^{-3})', ...
               'ttl', 'buoyancy mixing, time mean, depth-integrated')};
draw_maps_(R, rows, sprintf('LES %s bottom boundary layer; shelf slope only (blank: floor or flat). Dotted: sponge edge.', r1.config), ...
           fullfile(outdir, ['les_rotation_bbl_' o.name '.png']));

% ── downstream profiles and bulk ─────────────────────────────────────────
pal = double([0x25 0x7d 0xe0; 0xec 0x46 0x47; 0x00 0xb8 0x94; 0xf2 0xa6 0x00]) / 255;
ink2 = [0.4 0.4 0.4];
f = figure('Color', 'w', 'Position', [50 50 1700 950], 'Visible', 'off');
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for which = 1:2
    ax = nexttile(tl); prep_(ax);
    for k = 1:n
        r = R{k};
        if which == 1, yv = r.Ky; else, yv = r.Py; end
        plot(ax, r.yd, yv, '-', 'Color', pal(min(k, end), :), 'LineWidth', 2, 'DisplayName', [r.label ' (' r.rotation ')']);
    end
    set(ax, 'YScale', 'log');
    xregion(ax, o.upstream(1), o.upstream(2), 'FaceColor', [0.85 0.85 0.85], 'FaceAlpha', 0.35, 'HandleVisibility', 'off');
    xregion(ax, o.wake(1), o.wake(2), 'FaceColor', [0.95 0.75 0.4], 'FaceAlpha', 0.25, 'HandleVisibility', 'off');
    xline(ax, 0, '-', 'cape tip', 'Color', ink2, 'LabelVerticalAlignment', 'bottom', 'HandleVisibility', 'off');
    xlabel(ax, '(y - y_{cape}) / L, downstream of the cape tip (shaded: upstream and wake windows)');
    if which == 1
        ylabel(ax, '\int\int \epsilon_k dx dz (m^4 s^{-3})'); title(ax, 'KE dissipation along the flow (time mean)');
        legend(ax, 'Location', 'best', 'Interpreter', 'none');
    else
        ylabel(ax, '\int\int \epsilon_p dx dz (m^4 s^{-3})'); title(ax, 'buoyancy mixing along the flow, \epsilon_p = \chi_b / 2N^2');
    end
end
ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2);
B = [col(@(r) r.Kn), col(@(r) r.Pn), col(@(r) r.P / (r.P + r.K))];
hb = bar(ax, 1:3, B', 'grouped', 'EdgeColor', 'w', 'LineWidth', 1.5);
for k = 1:numel(hb), hb(k).FaceColor = pal(min(k, end), :); hb(k).DisplayName = lab{k}; end
set(ax, 'YScale', 'log', 'XTick', 1:3, 'XTickLabel', {'K / (V^3 L H)', 'P / (V^3 L H)', 'P / (P + K)'});
title(ax, 'bulk dissipation and mixing (statistics windows, outside the sponge; log scale)');
legend(ax, 'Location', 'best', 'Interpreter', 'none');
ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2);
hb = bar(ax, 1:n, col(@(r) r.dz / r.LO), 'EdgeColor', 'w', 'LineWidth', 1.5, 'FaceColor', 'flat');
hb.CData = pal(1:n, :);
yline(ax, 1, '--', '\Deltaz = L_O', 'Color', ink2, 'LabelHorizontalAlignment', 'left');
set(ax, 'XTick', 1:n, 'XTickLabel', lab, 'TickLabelInterpreter', 'none');
ylabel(ax, '\Deltaz / L_O');
title(ax, 'resolution: \Deltaz over the Ozmidov scale (\leq 1: resolved)');
title(tl, sprintf('LES %s: cyclonic vs anticyclonic (S_h = %.2f), model units', r1.config, r1.S_h), ...
      'FontWeight', 'bold', 'Interpreter', 'none');
png = fullfile(outdir, ['les_rotation_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_run_(d, o)
[~, r.label] = fileparts(d);
fm = fullfile(d, 'metadata.nc');
fa = fullfile(d, 'time_avg_3d.nc');
fs = fullfile(d, 'midshelf.nc');
for c = {fm, fa, fs}
    if ~isfile(c{1}), error('les_rotation: %s missing', c{1}); end
end
r.config = char(gatt_(fm, 'config', '?'));
r.rotation = char(gatt_(fm, 'rotation', 'cyclonic'));
r.f = gatt_(fm, 'f', NaN); r.N = gatt_(fm, 'N', NaN); r.V = gatt_(fm, 'V_m', NaN);
r.L = gatt_(fm, 'L_m', NaN); r.H = gatt_(fm, 'H_m', NaN); r.Tadv = gatt_(fm, 'T_adv', NaN);
r.Ro_h = gatt_(fm, 'Ro_h', NaN); r.Fr_h = gatt_(fm, 'Fr_h', NaN); r.S_h = gatt_(fm, 'S_h', NaN);
r.Ly = gatt_(fm, 'Ly', NaN); r.ycape = gatt_(fm, 'y_cape', NaN); r.dz = gatt_(fm, 'dz_top', NaN);
need = {'εk', 'χb', 'PV'};
for k = 1:numel(need)
    if ~has_var_(fa, need{k})
        error('les_rotation: %s has no %s: the run predates the Oceanostics output (2026-11-30)', fa, need{k});
    end
end
N2 = r.N^2;

% ── mid-shelf slice: the last snapshot ──
ts = double(ncread(fs, 'time'));
ks = numel(ts);
r.tsnap = ts(ks) / r.Tadv;
[Ro, r.xs, r.ys] = slice_(fs, 'Ro', ks);
q = slice_(fs, 'PV', ks);
r.Ron = Ro / r.Ro_h;
r.qn = q / (N2 * r.f);
inact = slice_(fs, 'inactive_nodes_ccc', 1);
r.wet_s = face_mask_(~logical(inact), numel(r.xs), numel(r.ys));
zs = double(rd_(fs, {'z_aac', 'z_aaf'}));
r.zmid = zs(1);

% ── 3D time means over the statistics windows ──
ta = double(ncread(fa, 'time'));
use = find(ta > (o.stats + 0.5) * r.Tadv);
if isempty(use), use = numel(ta); end
x = double(ncread(fa, 'x_caa')); y = double(ncread(fa, 'y_aca'));
dzv = double(rd_(fa, {'Δz_aac'}, []));
zc = double(ncread(fa, 'z_aac'));
if isempty(dzv), dzv = gradient(zc); end
dzv = reshape(abs(dzv), 1, 1, []);
dx = x(2) - x(1); dy = y(2) - y(1);
wet = ~logical(read3_(fa, 'inactive_nodes_ccc', []));
E = zeros(size(wet)); X = E; U = 0; V = 0; B = 0;
for t = use(:)'
    E = E + read3_(fa, 'εk', t) / numel(use);
    X = X + read3_(fa, 'χb', t) / numel(use);
    U = U + read3_(fa, 'u', t) / numel(use);
    V = V + read3_(fa, 'v', t) / numel(use);
    B = B + read3_(fa, 'b', t) / numel(use);
end
E(~wet) = 0; X(~wet) = 0;
P = X / (2 * N2);                                  % eps_p = chi_b / 2N^2
inside = reshape(y >= 0.1 * r.Ly, 1, []);
dV = dx * dy * dzv;
r.K = sum(E .* dV .* inside, 'all');
r.P = sum(P .* dV .* inside, 'all');
r.Kn = r.K / (r.V^3 * r.L * r.H);
r.Pn = r.P / (r.V^3 * r.L * r.H);
r.Ky = squeeze(sum(E .* dzv, [1 3])) * dx;          % m^4 s^-3 per unit y
r.Py = squeeze(sum(P .* dzv, [1 3])) * dx;
r.Ky(~inside) = NaN; r.Py(~inside) = NaN;
r.yd = (y(:)' - r.ycape) / r.L;
Ez = sum(E .* dzv, 3);
r.logEz = log10(Ez); r.logEz(Ez <= 0) = NaN;      % zero dissipation: no colour
r.wet_z = any(wet, 3);
r.x3 = x; r.y3 = y;
Pz = sum(P .* dzv, 3);
r.logPz = log10(Pz); r.logPz(Pz <= 0) = NaN;
nrm = r.V^3 * r.L * r.H;

% ── bottom boundary layer ──
% Cells within 'bbl' metres of the bottom (immersed or floor). On the
% shelf slope (bottom above the floor, |grad h| > 'slope_min', h smoothed
% over 5 x 5 cells), from the time-mean fields:
%   Ub    bottom-layer transport upslope relative to the interior just
%         above the layer, int ((u - u_int) . n_up) dz (the Ekman part),
%         over the Ekman transport scale C_d V^2 / |f|
%   N2b   (b at the first cell above the layer - b at the bottom cell) / dz,
%         over N^2: > 1 restratified, ~0 mixed, < 0 convective
[nx, ny, nz] = size(wet);
delta = o.bbl; if isempty(delta), delta = 2 * r.dz; end
r.delta = delta;
dz1 = squeeze(dzv); dz1 = dz1(:); zc = zc(:);
[has, kb] = max(wet, [], 3); kb(~has) = 1;
zb = zc(kb) - dz1(kb) / 2; zb(~has) = NaN;
hab = reshape(zc, 1, 1, []) - zb;
bbl = wet & hab < delta;
h = -zb; h(~has) = 0;
hs = movmean(movmean(h, 5, 1), 5, 2);
[gy, gx] = gradient(hs, dy, dx);                    % dims (x, y): gradient's first output is along dim 2
gm = hypot(gx, gy);
nxu = -gx ./ gm; nyu = -gy ./ gm;                   % upslope unit vector
k2 = min(kb + sum(bbl, 3), nz);
[I, J] = ndgrid(1:nx, 1:ny);
i1 = sub2ind([nx ny nz], I, J, kb); i2 = sub2ind([nx ny nz], I, J, k2);
% the Ekman part: the layer's velocity relative to the interior just above
% it, so flow crossing isobaths at all depths (around the cape) drops out
uc = to_c_(U, 1, nx); vc = to_c_(V, 2, ny);
Ub = sum(((uc - uc(i2)) .* nxu + (vc - vc(i2)) .* nyu) .* dzv .* bbl, 3);
r.CdUEk = gatt_(fm, 'C_d', NaN) * r.V^2 / abs(r.f);
slope = has & kb > 1 & gm > o.slope_min & any(bbl, 3) & k2 > kb;
r.Ubn = Ub / r.CdUEk; r.Ubn(~slope) = NaN;
N2b = (B(i2) - B(i1)) ./ (zc(k2) - zc(kb));
N2b(~has | k2 <= kb | ~wet(i2)) = NaN;
r.N2bn = N2b / N2; r.N2bn(~(has & kb > 1)) = NaN;
regs = {o.upstream, [o.wake(2), o.far]};
dV3 = dV .* wet;
for g = 1:2
    cm = slope & reshape(r.yd >= regs{g}(1) & r.yd <= regs{g}(2) & inside, 1, []);
    s = struct('y', regs{g});
    s.Ub = median(r.Ubn(cm), 'omitnan');
    s.N2b = median(r.N2bn(cm), 'omitnan');
    s.N2neg = mean(r.N2bn(cm & isfinite(r.N2bn)) < 0);
    s.Kbbl = sum(E .* dV3 .* bbl .* cm, 'all') / sum(E .* dV3 .* cm, 'all');
    s.Pbbl = sum(P .* dV3 .* bbl .* cm, 'all') / sum(P .* dV3 .* cm, 'all');
    s.Pcol = sum(P .* dV3 .* cm, 'all') / (r.V^3 * r.H * sum(cm, 'all') * dx * dy / r.L);   % per unit area, / (V^3 H / L)
    r.bl(g) = s;
end

% Ozmidov scale over turbulent cells (outside the sponge)
thr = o.eps_turb; if isempty(thr), thr = 0.02 * r.V^3 / r.L; end
r.epsthr = thr;
turb = wet & E > thr & inside;
r.epsT = mean(E(turb));
r.LO = 2 * pi * sqrt(r.epsT / r.N^3);

% ── windows along the flow, turbulent and quiet cells apart ──
wins = {o.upstream, o.wake, [o.wake(2), o.far], [-Inf Inf]};
r.winname = {'upstream', 'wake', 'far wake', 'all'};
EdV = E .* dV .* wet; PdV = P .* dV .* wet;
for g = 1:numel(wins)
    m = wet & reshape(r.yd >= wins{g}(1) & r.yd <= wins{g}(2) & inside, 1, []);
    mt = m & turb; mq = m & ~turb;
    w = struct('y', wins{g});
    w.K = sum(EdV(m), 'all') / nrm;  w.P = sum(PdV(m), 'all') / nrm;
    w.Kt = sum(EdV(mt), 'all') / nrm; w.Pt = sum(PdV(mt), 'all') / nrm;
    w.Kq = w.K - w.Kt; w.Pq = w.P - w.Pt;
    w.vturb = nnz(mt) / max(nnz(m), 1);
    r.win(g) = w;
end

% time-mean PV at the mid-shelf level
[~, kz] = min(abs(zc - r.zmid));
Q = zeros(numel(rd_(fa, {'x_faa'})), numel(rd_(fa, {'y_afa'})));
for t = use(:)'
    a = read3_(fa, 'PV', t);
    Q = Q + a(:, :, min(kz, size(a, 3))) / numel(use);
end
Qn = Q / (N2 * r.f);
wq = face_mask_(wet(:, :, min(kz, size(wet, 3))), size(Q, 1), size(Q, 2));
r.qneg = mean(Qn(wq) < 0);
r.qmin = min(Qn(wq));
fprintf('%-30s %s: snapshot t = %.1f T_adv, %d statistics window(s), %.1f%% of cells turbulent\n', ...
        r.label, r.rotation, r.tsnap, numel(use), 100 * nnz(turb) / max(nnz(wet & inside), 1));
end

function draw_maps_(R, rows, suptitle, png)
% one column per run, one row per struct in rows (key, grid 's' slice or
% '3' 3D horizontal grid, clim ([] = 5th-99.5th percentile), cmap, cb, ttl)
n = numel(R);
% maps are twice as tall as wide (3.2 x 6.4 km): size the figure to them
f = figure('Color', 'w', 'Position', [50 50 255 * n + 230, 1500], 'Visible', 'off');
outer = tiledlayout(f, numel(rows), 1, 'TileSpacing', 'compact', 'Padding', 'compact');
for row = 1:numel(rows)
    s = rows{row};
    if isempty(s.clim)
        a = cell2mat(cellfun(@(r) r.(s.key)(isfinite(r.(s.key))), R, 'UniformOutput', false));
        s.clim = [prctile(a, 5), prctile(a, 99.5)];
    end
    inner = tiledlayout(outer, 1, n, 'TileSpacing', 'compact', 'Padding', 'none');
    inner.Layout.Tile = row;
    for k = 1:n
        r = R{k};
        ax = nexttile(inner);
        Z = r.(s.key);
        if s.grid == 's', xs = r.xs; ys = r.ys; wet = r.wet_s; else, xs = r.x3; ys = r.y3; wet = r.wet_z; end
        Z(~wet) = NaN;
        pcolor(ax, xs / 1e3, ys / 1e3, Z'); shading(ax, 'flat');
        colormap(ax, s.cmap); clim(ax, s.clim);
        hold(ax, 'on');
        contour(ax, xs / 1e3, ys / 1e3, double(wet'), [0.5 0.5], 'k', 'LineWidth', 0.8);
        yline(ax, 0.1 * r.Ly / 1e3, ':', 'Color', [0.3 0.3 0.3]);
        set(ax, 'Color', [0.75 0.75 0.75], 'Layer', 'top', 'TickDir', 'out');
        axis(ax, 'equal', 'tight');
        xlabel(ax, 'x (km, model)');
        if k == 1, ylabel(ax, 'y (km, model)'); else, ax.YTickLabel = []; end
        if row == 1
            title(ax, sprintf('%s\n%s, t = %.0f T_{adv}', r.label, r.rotation, r.tsnap), 'Interpreter', 'none');
        end
    end
    cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = s.cb;
    title(inner, s.ttl, 'FontWeight', 'bold');
end
title(outer, suptitle, 'FontWeight', 'bold', 'Interpreter', 'none');
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

function a = to_c_(a, dim, n)
% a face field to cell centres along dim: n + 1 faces (bounded) or n (periodic)
m = size(a, dim);
if m == n + 1
    if dim == 1, a = (a(1:end-1, :, :) + a(2:end, :, :)) / 2; else, a = (a(:, 1:end-1, :) + a(:, 2:end, :)) / 2; end
elseif m == n
    a = (a + circshift(a, -1, dim)) / 2;
else
    error('les_rotation: %d faces along dim %d for %d cells', m, dim, n);
end
end

function [a, xs, ys] = slice_(f, name, t)
% a 2D horizontal slice (x, y) of variable name at record t, with its coordinates
info = ncinfo(f, name);
dims = {info.Dimensions.Name};
nd = numel(dims);
start = ones(1, nd); count = [info.Dimensions.Length];
it = find(strcmp(dims, 'time'));
if ~isempty(it), start(it) = t; count(it) = 1; end
a = double(squeeze(ncread(f, name, start, count)));
a(~isfinite(a)) = 0;
xs = double(ncread(f, dims{1})); ys = double(ncread(f, dims{2}));
end

function a = read3_(f, name, t)
info = ncinfo(f, name);
nd = numel(info.Dimensions);
if isempty(t) || ~any(strcmp({info.Dimensions.Name}, 'time'))
    a = double(ncread(f, name));
else
    start = ones(1, nd); count = [info.Dimensions.Length]; start(end) = t; count(end) = 1;
    a = double(ncread(f, name, start, count));
end
a = reshape(a, info.Dimensions(1).Length, info.Dimensions(2).Length, []);
a(~isfinite(a)) = 0;
end

function m = face_mask_(wetc, nx, ny)
% centre mask carried to a (possibly face) grid of nx x ny, nearest index
ix = min(1:nx, size(wetc, 1)); iy = min(1:ny, size(wetc, 2));
m = wetc(ix, iy);
end

function prep_(ax)
hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', [0.4 0.4 0.4], 'YColor', [0.4 0.4 0.4]);
end

function cm = diverging_()
% blue <-> gray <-> red, equal steps per arm (as in cape_transport)
blue = double([0x17 0x57 0xac]) / 255; mid = double([0xef 0xef 0xef]) / 255; red = double([0xb5 0x2a 0x2b]) / 255;
n = 128; s = linspace(0, 1, n)';
cm = [blue + (mid - blue) .* s; mid + (red - mid) .* s(2:end)];
end

function cm = seq_()
if exist('cmocean', 'file') == 2, cm = cmocean('thermal'); else, cm = parula(256); end
end

function tf = has_var_(f, name)
info = ncinfo(f);
tf = any(strcmp({info.Variables.Name}, name));
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name);
    if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try
        d = ncread(f, names{k}); return;
    catch
    end
end
if nargin > 2, d = default; return; end
error('les_rotation: none of {%s} in %s', strjoin(names, ', '), f);
end
