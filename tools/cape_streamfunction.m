function [T, R] = cape_streamfunction(runs, varargin)
% [T, R] = cape_streamfunction(runs, ...)   R: the per-run structs (fields psi, Psb, hb, ...)
%
% Recirculation and overturning streamfunctions of the time-mean flow in the
% cape runs, for each cape+shoal run and its cape-only twin, and their
% difference (the shoal's part). Zones, the shelf-break line and the window
% are those of cape_transport.m.
%
% The time-mean u at each (x, y) is split into its depth mean and the rest:
%   u = U/H + u'      U = int u dz, H the wet depth
%
% RECIRCULATION, the depth-integrated flow (U, V), as a map:
%   psi(x, y) = int_0^x V dx'                         [m^3/s]
% psi = 0 on the coast and on land; v = d(psi)/dx / H and u = -d(psi)/dy / H.
% Contours are streamlines of the depth-integrated flow. Along the coast
% psi < 0 means flow against v0 (southward): a recirculation against the
% coast, e.g. in the cape's lee. At the shelf-break line psi is the
% alongshore transport inshore of it.
%
% OVERTURNING along the shoal axis, from u' alone, averaged over y0 +- band*sigma
% (band = 0, the default: the single section through the shoal's axis):
%   Psi(x, z) = - < int_{-H}^{z} u' dz' >_y          [m^2/s, per metre of coast]
% Psi = 0 at the bottom and the surface, because u' has no depth mean, so it
% is the cross-shelf exchange flow over the shoal with the net (barotropic)
% cross-shelf transport removed: that part is in the recirculation map.
% Psi > 0 (solid): offshore above, onshore below; Psi < 0 (dashed): onshore
% above, offshore below. Colour: density (TEOS-10, gsw_rho, if the GSW toolbox
% is on the path; otherwise a linear fit at 25 C, 36 g/kg). Gray: the bottom
% along the axis (the model's immersed cells, the shoal included). Cells are weighted by their wet thickness
% (partial cells: from bottom_height and min_frac, read from the metadata or
% the run's src/sweep/*.toml entry); Psi sits on the cell faces with Psi = 0
% at the bottom of each column, interpolated to dz/4 for the contours.
% With band > 0 the average includes water
% deeper than the axis, so contours can end at the gray.
%
% Printed, per run and zone (mSv):
%   Q_bt     net cross-shelf transport through the shelf-break line (should
%            match cape_transport's zone totals)
%   X_brk    the zone's overturning at the line (as Psi above, integrated
%            over the zone): Psi(x_line, z) at its largest magnitude, signed.
%            + : surface water offshore, bottom water onshore; - : the reverse
%   Psi+/-   the zone's largest overturning cells, x < x_end
% and the same X_brk, Psi+/- for the shoal-axis section (m^2/s).
%   psi_min  the most negative recirculation on the shelf (x < x_line): the
%            strength of flow reversed against v0 there (0: none)
%   psi_brk  the mean of psi along the line in the zone: the alongshore
%            transport inshore of the shelf break
%
% runs: an N x 2 cell of {cape+shoal, cape-only} pairs, or a 1-D cell of
% single runs (then no differences). Labels, folders, cluster/label or full
% paths, as in cape_transport.
%
% Options:
%   'root'    sweep_output root (default: derecho scratch, or ../sweep_output)
%   'last'    days at the end averaged (default 30)
%   'strip'   sponge strip width at each y end, km (default 20)
%   'x_end'   offshore end of the plots and of Psi+/-, km (default: Lx minus
%             the east strip)
%   'name'    figure name (default: the run labels joined)
%   'isobaths' bathymetry contours on the psi maps, m (default [-5 -10 -15 -20])
%   'band'    half-width of the shoal-axis average, in units of the shoal's
%             sigma (default 0: the axis section alone)
%
% BATHYMETRY, from bottom_height in the run's top_*.nc: red isobaths of the
% shoal run on every psi map ('isobaths'). The shallowest is drawn over the whole
% bottom, so it also traces the cape's shoreface; the deeper ones only where
% the shoal run is more than 0.5 m shallower than its twin. Also
% the model's immersed cells on the shoal axis as the gray of the overturning
% panels (cape only, shoal, shoal - cape, left to right).
%
% Writes plots/cape_streamfunction_map_<name>.png (psi maps) and one
% plots/cape_streamfunction_xz_<label>.png per run or pair (Psi on the shoal axis).

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'last', 30);
addParameter(ip, 'strip', 20);
addParameter(ip, 'x_end', []);
addParameter(ip, 'name', '');
addParameter(ip, 'band', 0);
addParameter(ip, 'isobaths', [-5 -10 -15 -20]);
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if isvector(runs) && size(runs, 2) ~= 2, runs = runs(:); end
paired = size(runs, 2) == 2;

R = cell(size(runs));
for k = 1:numel(runs)
    R{k} = one_run_(find_run_(runs{k}, o.root), o);
end
rr = R'; rr = rr(:);
zn = {'upstream', 'cape S', 'cape N', 'lee'};

% ── table ────────────────────────────────────────────────────────────────
r1 = rr{1};
fprintf('\nTime-mean streamfunctions, last %g days. Shelf-break line x = %.1f km; zones (km): %s\n', ...
        o.last, r1.x_line / 1e3, sprintf('%g-%g ', [r1.zones(1:4); r1.zones(2:5)] / 1e3));
hdr = sprintf('%-26s %-9s %8s %8s %8s %8s %9s %9s', 'run', 'zone', 'Q_bt', 'X_brk', 'Psi+', 'Psi-', 'psi_min', 'psi_brk');
fprintf('%s\n%s\n', hdr, repmat('-', 1, numel(hdr)));
rows = {};
for k = 1:numel(rr)
    r = rr{k};
    for z = 1:4
        m = r.met(z, :);
        fprintf('%-26s %-9s %8.2f %8.2f %8.2f %8.2f %9.2f %9.2f\n', r.label, zn{z}, m / 1e3);
        rows(end + 1, :) = [{r.label, zn{z}}, num2cell(m / 1e3)]; %#ok<AGROW>
    end
end
T = cell2table(rows, 'VariableNames', {'run', 'zone', 'Q_bt', 'X_brk', 'Psi_pos', 'Psi_neg', 'psi_min', 'psi_brk'});
fprintf(['mSv. Q_bt: net cross-shelf transport through the line (u > 0 offshore). X_brk: the overturning at the line,\n' ...
         'signed (+: offshore above, onshore below). Psi+/-: the largest overturning cells in the zone.\n' ...
         'psi_min: the most negative depth-integrated streamfunction on the shelf (flow reversed against v0).\n' ...
         'psi_brk: the alongshore transport inshore of the line.\n']);
fprintf('\nShoal axis section (y0 +- %g sigma), m^2/s per metre of coast\n%-26s %8s %8s %8s\n', o.band, 'run', 'X_brk', 'Psi+', 'Psi-');
for k = 1:numel(rr)
    fprintf('%-26s %8.3f %8.3f %8.3f\n', rr{k}.label, rr{k}.metb);
end
if paired
    for p = 1:size(R, 1)
        fprintf('%-26s %8.3f %8.3f %8.3f   (shoal - cape only)\n', [R{p, 1}.label ' diff'], R{p, 1}.metb - R{p, 2}.metb);
    end
end
if paired
    fprintf('\nShoal contribution = (cape + shoal) - (cape only)\n');
    fprintf('%s\n%s\n', strrep(hdr, 'run  ', 'pair '), repmat('-', 1, numel(hdr)));
    for p = 1:size(R, 1)
        a = R{p, 1}; b = R{p, 2};
        for z = 1:4
            fprintf('%-26s %-9s %8.2f %8.2f %8.2f %8.2f %9.2f %9.2f\n', a.label, zn{z}, (a.met(z, :) - b.met(z, :)) / 1e3);
        end
    end
end

% ── figures ──────────────────────────────────────────────────────────────
if ~isfolder(o.outdir), mkdir(o.outdir); end
name = o.name;
if isempty(name), name = strjoin(cellfun(@(r) r.label, rr, 'UniformOutput', false), '_'); end
map_figure_(R, paired, o, fullfile(o.outdir, sprintf('cape_streamfunction_map_%s.png', name)));
for p = 1:size(R, 1)
    if paired, grp = {R{p, 1}, R{p, 2}}; else, grp = R(p); end
    png = fullfile(o.outdir, sprintf('cape_streamfunction_xz_%s.png', grp{1}.label));
    xz_figure_(grp, o, png);
end
end

% ═════════════════════════════════════════════════════════════════════════
function map_figure_(R, paired, o, png)
np = size(R, 1);
ncol = 1 + 2 * paired;
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 330 * ncol * min(np, 2) 900 * ceil(np / 2)]);
tl = tiledlayout(f, ceil(np / 2), ncol * min(np, 2), 'TileSpacing', 'compact', 'Padding', 'compact');
cm = diverging_();
pm = max(cellfun(@(r) max(abs(r.psi(r.show_xy)), [], 'omitnan'), R(:)));
for p = 1:np
    if paired, grp = {R{p, 1}, R{p, 2}}; else, grp = R(p); end
    hs = {grp{1}.hb, shoal_isobaths_(grp)};               % shoal run's bottom: whole, masked to the shoal
    for k = 1:numel(grp)
        r = grp{k};
        ax = nexttile(tl);
        psi_panel_(ax, r, r.psi, pm, cm, r.label, hs);
    end
    if paired
        a = R{p, 1}; b = R{p, 2};
        d = a.psi - b.psi;
        dm = max(abs(d(a.show_xy & b.show_xy)), [], 'omitnan');
        ax = nexttile(tl);
        psi_panel_(ax, a, d, dm, cm, sprintf('shoal part: %s - cape only', a.label), hs);
    end
end
title(tl, {sprintf('Depth-integrated (recirculation) streamfunction \\psi = \\int_0^x V dx'', mSv, last %g days', o.last), ...
           sprintf('dashed: the shelf-break line; dotted: zone edges; red: the shoal run''s isobaths (%s m)', strjoin(arrayfun(@(v) sprintf('%g', v), R{1}.isobaths, 'UniformOutput', false), ', '))}, 'FontWeight', 'bold');
exportgraphics(f, png, 'Resolution', 150);
close(f);
fprintf('Wrote %s\n', png);
end

function psi_panel_(ax, r, P, pm, cm, ttl, hs)
x = r.xk; y = r.ykm;
P = P'; P(~r.wet2d') = NaN;
ix = x <= r.x_end / 1e3; iy = y >= r.zones(1) / 1e3 & y <= r.zones(5) / 1e3;
P = P(iy, ix) / 1e3; pm = max(pm / 1e3, eps);
imagesc(ax, x(ix), y(iy), P, 'AlphaData', ~isnan(P));
set(ax, 'YDir', 'normal', 'Color', [0.78 0.78 0.76]);
hold(ax, 'on');
lv = nice_levels_(pm, 10);
if any(abs(P(:)) > 0)
    contour(ax, x(ix), y(iy), P, lv(lv > 0), 'k-', 'LineWidth', 0.6);
    contour(ax, x(ix), y(iy), P, lv(lv < 0), 'k--', 'LineWidth', 0.6);
    contour(ax, x(ix), y(iy), P, [0 0], 'k-', 'LineWidth', 1.4);
end
xline(ax, r.x_line / 1e3, '--', 'Color', [0.15 0.15 0.15], 'LineWidth', 1);
for zb = r.zones(2:4), yline(ax, zb / 1e3, ':', 'Color', [0.3 0.3 0.3]); end
lv0 = sort(r.isobaths, 'descend');
for q = 1:2
    if isempty(hs{q}), continue; end
    if q == 1, lq = lv0(1) * [1 1]; else, lq = lv0(2:end); end
    hh = hs{q}(ix, iy)';
    if isempty(lq) || ~any(isfinite(hh(:))), continue; end
    [cc, hc] = contour(ax, x(ix), y(iy), hh, lq, '-', 'Color', [0.85 0.1 0.1], 'LineWidth', 1.1);
    clabel(cc, hc, 'Color', [0.85 0.1 0.1], 'FontSize', 7, 'LabelSpacing', 400);
end
colormap(ax, cm); clim(ax, [-pm pm]);
cb = colorbar(ax); cb.Label.String = 'mSv';
axis(ax, 'image');
xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)');
title(ax, strrep(ttl, '_', '\_'), 'FontSize', 9);
end

% ═════════════════════════════════════════════════════════════════════════
function xz_figure_(grp, o, png)
% Sized as the x-z row of vishoals: 1350 x 700 px on a 3 x 6 grid, so each
% panel is ~225 x 233 px, with its fonts and an inside colorbar
paired = numel(grp) == 2;
ncol = numel(grp) + paired;
W = 225 * ncol + 90; Hf = 330;
f = figure('Visible', 'off', 'Color', 'w', 'Position', [80 50 W Hf]);
tl = tiledlayout(f, 1, ncol, 'TileSpacing', 'compact', 'Padding', 'compact');
pm = max(cellfun(@(r) max(abs(r.Psb(:)), [], 'omitnan'), grp));
rho = cell2mat(cellfun(@(r) r.rhob(:), grp(:), 'UniformOutput', false));
sl = [min(rho, [], 'omitnan'), max(rho, [], 'omitnan')];
if ~(diff(sl) > 0), sl = sl + [-1 1] * 1e-3; end
% left to right: cape only, shoal, shoal - cape
if paired, ord = [2 1]; names = {'shoal', 'cape only'}; else, ord = 1; names = {grp{1}.label}; end
ax = gobjects(ncol, 1); cb = gobjects(ncol, 1); st = zeros(ncol, 1);
for k = 1:numel(ord)
    r = grp{ord(k)};
    ax(k) = nexttile(tl);
    st(k) = xz_panel_(ax(k), r, r.Psb, r.rhob, pm, sl, dense_(), names{ord(k)}, r.hb0, 14, k == 1);
    cb(k) = colorbar(ax(k)); cb(k).Title.String = 'kg m^{-3}';
end
if paired
    a = grp{1}; b = grp{2};
    D = a.Psb - b.Psb;
    dm = max(abs(D(:)), [], 'omitnan');
    ax(ncol) = nexttile(tl);
    st(ncol) = xz_panel_(ax(ncol), a, D, [], dm, [], diverging_(), 'shoal - cape', a.hb0, 10, false);
    cb(ncol) = colorbar(ax(ncol)); cb(ncol).Title.String = 'm^2 s^{-1}';
end
if o.band > 0, wtxt = sprintf('y_0 \\pm %g\\sigma', o.band); else, wtxt = 'y = y_0'; end
labs = strjoin(cellfun(@(r) strrep(r.label, '_', '\_'), grp(ord), 'UniformOutput', false), ', ');
title(tl, {labs, sprintf('overturning \\Psi (u minus its depth mean), shoal axis %s, last %g d', wtxt, o.last), ...
           sprintf('contours every %.2g m^2 s^{-1} (difference %.2g); solid: offshore above', st(1), st(end))}, ...
      'FontSize', 10, 'FontWeight', 'normal');
drawnow;
for k = 1:ncol
    axP = ax(k).Position;
    cb(k).Position = [axP(1) + 0.02 * 1350 / W, axP(2) + 0.04, 0.015 * 1350 / W, axP(4) * 0.35];
    cb(k).YAxisLocation = 'right'; cb(k).FontSize = 11; cb(k).Title.FontSize = 11;
end
exportgraphics(f, png, 'Resolution', 200);
close(f);
fprintf('Wrote %s\n', png);
end

function step = xz_panel_(ax, r, P, S, pm, sl, cm, ttl, hb0, nlev, first)
x = r.xk; z = r.zk; zf = r.zf;
ix = x <= r.x_end / 1e3;
xs = x(ix);
zb = min(z) - 0.5 * abs(z(2) - z(1));
P = P(ix, :)'; pm = max(pm, eps);
if isempty(S)
    % the model's cells: a cell is gray only if it holds no water at all
    wc = double(r.wetb(ix, :)');
    wf = interp1(z, wc, min(max(zf, min(z)), max(z)), 'nearest') > 0;
    Pc = P; Pc(~wf) = NaN; Pc(wf & isnan(Pc)) = 0;
    imagesc(ax, xs, zf, Pc, 'AlphaData', ~isnan(Pc));
    clim(ax, [-pm pm]);
else
    S = S(ix, :)';
    imagesc(ax, xs, z, S, 'AlphaData', ~isnan(S));
    clim(ax, sl);
end
colormap(ax, cm);
set(ax, 'YDir', 'normal', 'Color', [0.9 0.9 0.9], 'Layer', 'top', 'LineWidth', 0.8);
box(ax, 'on'); hold(ax, 'on');
lv = nice_levels_(pm, nlev); step = lv(2) - lv(1);
if any(abs(P(:)) > 0)
    contour(ax, xs, zf, P, lv(lv > 0), 'k-', 'LineWidth', 0.7);
    contour(ax, xs, zf, P, lv(lv < 0), 'k--', 'LineWidth', 0.7);
end
xline(ax, r.x_line / 1e3, '--', 'Color', [0.15 0.15 0.15]);
xlim(ax, [min(xs) max(xs)]); ylim(ax, [zb 0]);
set(ax, 'FontSize', 14);
xlabel(ax, 'x (km)', 'FontSize', 16, 'FontWeight', 'bold');
if first, ylabel(ax, 'z (m)', 'FontSize', 16, 'FontWeight', 'bold'); else, yticklabels(ax, []); end
title(ax, ttl, 'FontSize', 18, 'FontWeight', 'bold');
end

function cm = dense_()
% cmocean 'dense' if it is on the path; otherwise a close copy of its anchors
if exist('cmocean', 'file') == 2
    cm = cmocean('dense'); return;
end
a = [0.902 0.945 0.945; 0.690 0.851 0.886; 0.541 0.722 0.902; 0.459 0.565 0.910; ...
     0.471 0.380 0.835; 0.451 0.231 0.675; 0.373 0.110 0.471; 0.212 0.055 0.212];
cm = interp1(linspace(0, 1, size(a, 1)), a, linspace(0, 1, 256));
end

function lv = nice_levels_(pm, n)
% n levels per sign, at a round step
st = pm / n;
p10 = 10 ^ floor(log10(st));
c = [1 2 5 10];
st = p10 * c(find(st <= c * p10 * (1 + 1e-9), 1));
lv = st * (-ceil(pm / st):ceil(pm / st));
lv(lv == 0) = [];
end

% ═════════════════════════════════════════════════════════════════════════
function r = one_run_(d, o)
[~, folder] = fileparts(d);
favg = dir(fullfile(d, 'time_avg_3d_*.nc'));
fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(favg) || isempty(fmeta)
    error('cape_streamfunction: %s needs time_avg_3d_*.nc and sweep_metadata_*.nc', d);
end
favg = fullfile(d, favg(1).name);
fm = fullfile(d, fmeta(1).name);
r.label = regexprep(folder, '^sweep_\d+_', '');
fprintf('Reading %s\n', favg);

r.Ly = gatt_(fm, 'Ly', NaN);
r.y0 = gatt_(fm, 'shoal_y0', r.Ly / 2);
cape = gatt_(fm, 'cape_length', 0);
sigma = gatt_(fm, 'sigma', 4600);
r.x_line = gatt_(fm, 'jet_xs', 47e3);
b = cape; if b <= 0, b = 2 * sigma; end
s = o.strip * 1e3;
r.zones = [s, r.y0 - b, r.y0, r.y0 + b, r.Ly - s];

x = double(rd_(favg, {'x_caa', 'xC', 'xc'})); x = x(:);
y = double(rd_(favg, {'y_aca', 'yC', 'yc'})); y = y(:);
z = double(rd_(favg, {'z_aac', 'zC', 'zc'})); z = z(:);
dz = double(rd_(favg, {'Δz_aac'}, [])); if isempty(dz), dz = gradient(z); end
dz = dz(:);
dx = x(2) - x(1); dy = y(2) - y(1);
nx = numel(x); ny = numel(y); nz = numel(z);
if isnan(r.Ly), r.Ly = max(y) + dy / 2; r.y0 = r.Ly / 2; r.zones = [s, r.y0 - b, r.y0, r.y0 + b, r.Ly - s]; end
r.Lx = gatt_(fm, 'Lx', max(x) + dx / 2);
r.x_end = r.Lx - gatt_(fm, 'east_sponge_width', 0);
if ~isempty(o.x_end), r.x_end = o.x_end * 1e3; end

ta = double(ncread(favg, 'time'));
td = ta / 86400;
use = find(ta > 0 & td >= td(end) - o.last + 1e-6);
if isempty(use), use = numel(ta); end
m = numel(use);
nm = @(c) pick_(favg, c);
un = nm({'u_c', 'u'}); vn = nm({'v_c', 'v'}); tn = nm({'T'}); sn = nm({'S'});
u = zeros(nx, ny, nz); v = u; Tm = u; Sm = u; wet = false(nx, ny, nz);
for n = use(:)'
    rd = @(name) double(ncread(favg, name, [1 1 1 n], [nx ny nz 1]));
    u3 = rd(un); v3 = rd(vn);
    u = u + u3 / m; v = v + v3 / m;
    Tm = Tm + rd(tn) / m; Sm = Sm + rd(sn) / m;
    wet = wet | u3 ~= 0 | v3 ~= 0;
end
u(~wet) = 0; v(~wet) = 0;
% bathymetry: bottom_height (nx, ny) from top_*.nc; the profile along y0
r.hb = []; r.hb0 = [];
ftop = dir(fullfile(d, 'top_*.nc'));
if ~isempty(ftop)
    try
        hb = double(ncread(fullfile(d, ftop(1).name), 'bottom_height'));
        hb = hb(:, :, 1, 1);
        if isequal(size(hb), [nx ny])
            r.hb = hb;
            [~, j0] = min(abs(y - r.y0));
            r.hb0 = hb(:, j0);
        end
    catch
    end
end
if isempty(r.hb), warning('cape_streamfunction: no bottom_height in %s/top_*.nc; no bathymetry drawn', d); end

% wet thickness of each cell. With partial cells the bottom cell holds only
% the part above the bottom, at least min_frac of dz (Oceananigans lowers the
% bottom to give it that); full cells otherwise.
[r.partial, ef] = partial_cells_(r.label, fm);
DZ = reshape(dz, 1, 1, []);
if r.partial && ~isempty(r.hb)
    frac = min(max((reshape(z + dz / 2, 1, 1, []) - r.hb) ./ DZ, 0), 1);
    frac(frac > 0 & frac < ef) = ef;
    DZe = frac .* DZ .* wet;
else
    DZe = DZ .* wet;
end
H = sum(DZe, 3);                                         % wet depth (nx, ny)
U = sum(u .* DZe, 3); V = sum(v .* DZe, 3);              % m^2/s
r.wet2d = H > 0;

% recirculation
r.psi = cumsum(V * dx, 1);                               % m^3/s, 0 at x = 0
r.psi(~r.wet2d) = NaN;
r.show_xy = r.wet2d & x <= r.x_end & y' >= r.zones(1) & y' <= r.zones(5);

% overturning by zone, from u minus its depth mean
up = (u - U ./ max(H, eps)) .* wet;                      % u'
[~, kz] = sort(z);                                       % bottom -> top
alpha = 2.94e-4; beta = 7.3e-4;
r.Psi = NaN(nx, nz, 4); r.sig = NaN(nx, nz, 4);
[~, ixl] = min(abs(x - r.x_line)); r.x_line = x(ixl);
r.met = zeros(4, 6);
for k = 1:4
    jk = y >= r.zones(k) & y < r.zones(k + 1);
    Uy = squeeze(sum(up(:, jk, :) .* DZe(:, jk, :) * dy, 2));   % (nx, nz), m^3/s per cell
    P = zeros(nx, nz);
    P(:, kz) = -cumsum(Uy(:, kz), 2);
    wz = squeeze(any(wet(:, jk, :), 2));
    P(~wz) = NaN;
    r.Psi(:, :, k) = P;
    Tz = Tm(:, jk, :); Sz = Sm(:, jk, :); wk = wet(:, jk, :);
    Tz(~wk) = NaN; Sz(~wk) = NaN;
    Tz = squeeze(mean(Tz, 2, 'omitnan')); Sz = squeeze(mean(Sz, 2, 'omitnan'));
    sg = 1025 * (-alpha * Tz + beta * Sz);
    r.sig(:, :, k) = sg - mean(sg(:), 'omitnan');
    % metrics
    Qbt = sum(U(ixl, jk)) * dy;
    pl = P(ixl, :); [~, i] = max(abs(pl)); Xb = pl(i); if isempty(Xb) || isnan(Xb), Xb = 0; end
    Pin = P(x <= r.x_end, :);
    ps = r.psi(x < r.x_line, jk);
    r.met(k, :) = [Qbt, Xb, max([Pin(:); 0], [], 'omitnan'), min([Pin(:); 0], [], 'omitnan'), ...
                   min([ps(:); 0], [], 'omitnan'), mean(r.psi(ixl, jk), 'omitnan')];
    r.met(k, abs(r.met(k, :)) < 0.5) = 0;                % below 0.5 m^3/s: print 0, not -0.00
end
r.xk = x / 1e3; r.ykm = y / 1e3; r.zk = z; r.isobaths = o.isobaths;

% overturning on the shoal axis: y0 +- band*sigma, or the nearest row
if o.band > 0
    jb = abs(y - r.y0) <= o.band * sigma;
else
    [~, j0] = min(abs(y - r.y0)); jb = false(ny, 1); jb(j0) = true;
end
Uy = squeeze(mean(up(:, jb, :) .* DZe(:, jb, :), 2));    % (nx, nz), m^2/s per cell
Dz = squeeze(mean(DZe(:, jb, :), 2));                     % mean wet thickness per cell
% Psi on the cell faces, 0 at the bottom of the wet column, then onto a fine
% z grid (dz/4), so contours follow the real bottom rather than the levels
zs = z(kz); Uy = Uy(:, kz); Dz = Dz(:, kz);
r.zf = (min(zs) - dz(1) / 2 : dz(1) / 4 : 0)';
P = NaN(nx, numel(r.zf));
for i = 1:nx
    kw = find(Dz(i, :) > 0);
    if isempty(kw), continue; end
    zt = zs(kw) + dz(kw(1)) / 2;                         % top faces of the wet cells
    zbot = zt(1) - Dz(i, kw(1));                         % the bottom of the wet column
    pf = [0, -cumsum(Uy(i, kw))];                        % Psi at zbot and at each top face
    zz = [zbot; zt(:)];
    in = r.zf >= zbot & r.zf <= zt(end);
    P(i, in) = interp1(zz, pf, r.zf(in));
end
r.Psb = P;
[~, jax] = min(abs(y - r.y0));
r.wetb = squeeze(wet(:, jax, :));                        % the model's wet cells on the axis (nx, nz)
Tz = Tm(:, jb, :); Sz = Sm(:, jb, :); wk = wet(:, jb, :);
Tz(~wk) = NaN; Sz(~wk) = NaN;
Tz = squeeze(mean(Tz, 2, 'omitnan')); Sz = squeeze(mean(Sz, 2, 'omitnan'));
if exist('gsw_rho', 'file') == 2
    r.rhob = gsw_rho(Sz, Tz, -repmat(z', nx, 1)); r.rho_note = '';
else
    r.rhob = 1024 + 1025 * (-alpha * (Tz - 25) + beta * (Sz - 36)); r.rho_note = ', linear EOS';
end
pl = P(ixl, :); [~, i] = max(abs(pl)); Xb = pl(i); if isempty(Xb) || isnan(Xb), Xb = 0; end
Pin = P(x <= r.x_end, :);
r.metb = [Xb, max([Pin(:); 0], [], 'omitnan'), min([Pin(:); 0], [], 'omitnan')];

end

function [pc, ef] = partial_cells_(label, fm)
% partial cells and min_frac: from the metadata (runs after 2026-12-08), else
% from the run's entry in src/sweep/*.toml; full cells if neither says
pc = gatt_(fm, 'partial_cells', []); ef = gatt_(fm, 'min_frac', 0.5);
if ~isempty(pc), pc = pc == 1; return; end
pc = false;
here = fileparts(mfilename('fullpath'));
tf = dir(fullfile(here, '..', 'src', 'sweep', '*.toml'));
for k = 1:numel(tf)
    txt = fileread(fullfile(tf(k).folder, tf(k).name));
    blocks = strsplit(txt, '[[runs]]');
    for b = 2:numel(blocks)
        if isempty(regexp(blocks{b}, ['run_label\s*=\s*"' regexptranslate('escape', label) '"'], 'once')), continue; end
        pc = ~isempty(regexp(blocks{b}, 'partial_cells\s*=\s*true', 'once'));
        t = regexp(blocks{b}, 'min_frac\s*=\s*([0-9.eE+-]+)', 'tokens', 'once');
        if ~isempty(t), ef = str2double(t{1}); end
        if pc, desc = sprintf('partial cells, min_frac %g', ef); else, desc = 'full cells'; end
        fprintf('  %s: %s (from %s)\n', label, desc, tf(k).name);
        return;
    end
end
warning('cape_streamfunction: %s not in the metadata or src/sweep/*.toml; assuming full bottom cells', label);
end

% ── helpers (as in cape_transport.m) ─────────────────────────────────────
function cm = diverging_()
blue = double([0x17 0x57 0xac]) / 255; mid = double([0xef 0xef 0xef]) / 255; red = double([0xb5 0x2a 0x2b]) / 255;
n = 128; s = linspace(0, 1, n)';
cm = [blue + (mid - blue) .* s; mid + (red - mid) .* s(2:end)];
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));
    c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]);
c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c)
    error('cape_streamfunction: no run folder matching "%s" under %s', name, root);
elseif numel(c) > 1
    fprintf('Several folders match "%s":\n', name);
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('cape_streamfunction: "%s" is ambiguous; pass cluster/run or a full path', name);
end
d = fullfile(c.folder, c.name);
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name);
    if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function n = pick_(f, names)
info = ncinfo(f);
have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('cape_streamfunction: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try
        d = ncread(f, names{k}); return;
    catch
    end
end
if nargin > 2, d = default; return; end
error('cape_streamfunction: none of {%s} in %s', strjoin(names, ', '), f);
end

function hs = shoal_isobaths_(grp)
% the shoal run's bottom, NaN away from the shoal (not > 0.5 m above its twin)
hs = grp{1}.hb;
if isempty(hs), return; end
if numel(grp) == 2 && ~isempty(grp{2}.hb) && isequal(size(grp{2}.hb), size(hs))
    hs(~(hs - grp{2}.hb > 0.5)) = NaN;
end
end
