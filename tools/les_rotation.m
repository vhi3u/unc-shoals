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
%
% Returns a table, one row per run (prints it), and writes
% animations/les_rotation_maps_<name>.png and les_rotation_<name>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/les';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'les_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'stats', 10);
addParameter(ip, 'eps_turb', []);
addParameter(ip, 'name', '');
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
          'RowNames', matlab.lang.makeUniqueStrings(lab), ...
          'VariableNames', {'rotation', 'f', 'K', 'P', 'K_norm', 'P_norm', 'mix_share', 'q_neg', 'q_min', 'L_O', 'dz_over_LO'});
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
fprintf('\n');

% ── maps ─────────────────────────────────────────────────────────────────
if isempty(o.name)
    o.name = strjoin(lab', '__');
    if numel(o.name) > 120, o.name = o.name(1:120); end
end
outdir = fullfile(here, '..', 'animations');
if ~isfolder(outdir), mkdir(outdir); end
% maps are twice as tall as wide (3.2 x 6.4 km): size the figure to them
f = figure('Color', 'w', 'Position', [50 50 255 * n + 230, 1500], 'Visible', 'off');
outer = tiledlayout(f, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
rows = {struct('key', 'Ron', 'clim', [-10 10], 'cmap', diverging_(), 'cb', 'Ro / Ro_h', ...
               'ttl', 'vertical vorticity, snapshot (Ro = \zeta/f > 0 cyclonic)'), ...
        struct('key', 'qn', 'clim', [-4 4], 'cmap', diverging_(), 'cb', 'q / (N^2 f)', ...
               'ttl', 'Ertel PV, snapshot (< 0: centrifugal/symmetric instability possible)'), ...
        struct('key', 'logEz', 'clim', [], 'cmap', seq_(), 'cb', 'log_{10} \int\epsilon_k dz (m^3 s^{-3})', ...
               'ttl', 'KE dissipation, time mean, depth-integrated')};
allE = cell2mat(cellfun(@(r) r.logEz(isfinite(r.logEz)), R, 'UniformOutput', false));
rows{3}.clim = [prctile(allE, 5), prctile(allE, 99.5)];
for row = 1:3
    s = rows{row};
    inner = tiledlayout(outer, 1, n, 'TileSpacing', 'compact', 'Padding', 'none');
    inner.Layout.Tile = row;
    for k = 1:n
        r = R{k};
        ax = nexttile(inner);
        Z = r.(s.key);
        if row < 3, xs = r.xs; ys = r.ys; wet = r.wet_s; else, xs = r.x3; ys = r.y3; wet = r.wet_z; end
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
title(outer, sprintf('LES %s, mid-shelf z = %.0f m (model); S_h = %.2f. Dotted: sponge edge.', r1.config, r1.zmid, r1.S_h), ...
      'FontWeight', 'bold', 'Interpreter', 'none');
png = fullfile(outdir, ['les_rotation_maps_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);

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
    xline(ax, 0, '-', 'cape tip', 'Color', ink2, 'LabelVerticalAlignment', 'bottom', 'HandleVisibility', 'off');
    xlabel(ax, '(y - y_{cape}) / L, downstream of the cape tip');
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
E = zeros(size(wet)); X = E;
for t = use(:)'
    E = E + read3_(fa, 'εk', t) / numel(use);
    X = X + read3_(fa, 'χb', t) / numel(use);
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

% Ozmidov scale over turbulent cells (outside the sponge)
thr = o.eps_turb; if isempty(thr), thr = 0.02 * r.V^3 / r.L; end
turb = wet & E > thr & inside;
r.epsT = mean(E(turb));
r.LO = 2 * pi * sqrt(r.epsT / r.N^3);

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
