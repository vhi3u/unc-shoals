function T = cape_streamfunction(runs, varargin)
% T = cape_streamfunction(runs, ...)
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
% OVERTURNING in each zone along y (upstream, cape S, cape N, lee), from u'
% alone:
%   Psi(x, z) = - int_zone int_{-H}^{z} u' dz' dy     [m^3/s]
% Psi = 0 at the bottom and the surface, because u' has no depth mean. So
% it is the zone's cross-shelf exchange flow, with its net (barotropic)
% cross-shelf transport removed: that part is in the recirculation map and
% in cape_transport's zone totals. Psi > 0 (solid): offshore above, onshore
% below; Psi < 0 (dashed): onshore above, offshore below. Colour: the zone
% mean density anomaly from a linear fit to TEOS-10 at 25 C, 36 g/kg
% (alpha 2.94e-4 1/K, beta 7.3e-4 kg/g; for contours only).
%
% Printed, per run and zone (mSv):
%   Q_bt     net cross-shelf transport through the shelf-break line (should
%            match cape_transport's zone totals)
%   X_brk    the overturning at the line: Psi(x_line, z) at its largest
%            magnitude, signed. + : surface water offshore, bottom water
%            onshore (upwelling-like exchange); - : the reverse
%   Psi+/-   the largest overturning cells anywhere in the zone, x < x_end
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
%
% BATHYMETRY, from bottom_height in the run's top_*.nc: red isobaths (-5, -10,
% -15, -20 m) of the shoal on the psi maps (where the shoal run is more than
% 0.5 m shallower than its cape-only twin; all of them for single runs), and
% the shoal run's bottom along the shoal axis, y = shoal_y0, as a red line on
% every overturning panel, so the shoal's full extent shows in each zone.
%
% Writes plots/cape_streamfunction_map_<name>.png (psi maps) and one
% plots/cape_streamfunction_xz_<label>.png per run or pair (Psi by zone).

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'last', 30);
addParameter(ip, 'strip', 20);
addParameter(ip, 'x_end', []);
addParameter(ip, 'name', '');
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
    xz_figure_(grp, zn, o, png);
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
    hs = shoal_isobaths_(grp);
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
title(tl, sprintf(['Depth-integrated (recirculation) streamfunction \\psi = \\int_0^x V dx'', mSv, last %g days. ' ...
                   'Dashed: the shelf-break line; dotted: zone edges; red: the shoal''s isobaths (m)'], o.last), 'FontWeight', 'bold');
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
if ~isempty(hs)
    hh = hs(ix, iy)';
    if any(isfinite(hh(:)))
        [cc, hc] = contour(ax, x(ix), y(iy), hh, -[5 10 15 20], '-', 'Color', [0.85 0.1 0.1], 'LineWidth', 1.1);
        clabel(cc, hc, 'Color', [0.85 0.1 0.1], 'FontSize', 7, 'LabelSpacing', 400);
    end
end
colormap(ax, cm); clim(ax, [-pm pm]);
cb = colorbar(ax); cb.Label.String = 'mSv';
axis(ax, 'image');
xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)');
title(ax, strrep(ttl, '_', '\_'), 'FontSize', 9);
end

% ═════════════════════════════════════════════════════════════════════════
function xz_figure_(grp, zn, o, png)
paired = numel(grp) == 2;
nrow = numel(grp) + paired;
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1700 330 * nrow]);
tl = tiledlayout(f, nrow, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
cm = diverging_();
pm = max(cellfun(@(r) max(abs(r.Psi(:)), [], 'omitnan'), grp));
sig = cell2mat(cellfun(@(r) r.sig(:), grp(:), 'UniformOutput', false));
sl = [min(sig, [], 'omitnan'), max(sig, [], 'omitnan')];
if ~(diff(sl) > 0), sl = sl + [-1 1] * 1e-3; end
for k = 1:numel(grp)
    r = grp{k};
    for z = 1:4
        ax = nexttile(tl);
        xz_panel_(ax, r, squeeze(r.Psi(:, :, z)), squeeze(r.sig(:, :, z)), pm, sl, [], ...
                  sprintf('%s, %s', r.label, zn{z}), grp{1}.hb0);
        if z == 4, cb = colorbar(ax); cb.Label.String = '\sigma anomaly (kg m^{-3})'; end
    end
end
if paired
    a = grp{1}; b = grp{2};
    D = a.Psi - b.Psi;
    dm = max(abs(D(:)), [], 'omitnan');
    for z = 1:4
        ax = nexttile(tl);
        xz_panel_(ax, a, squeeze(D(:, :, z)), [], dm, [], cm, sprintf('shoal part (difference), %s', zn{z}), a.hb0);
        if z == 4, cb = colorbar(ax); cb.Label.String = '\Delta\Psi (mSv)'; end
    end
end
title(tl, sprintf(['Overturning \\Psi = -\\int_{zone}\\int_{-H}^{z} u'' dz'' dy (u'' = u minus its depth mean), mSv, last %g days. ' ...
                   'Solid: offshore above, onshore below; dashed: the reverse. Dashed line: shelf break; red: the bottom along the shoal axis'], o.last), ...
      'FontWeight', 'bold', 'FontSize', 10);
exportgraphics(f, png, 'Resolution', 150);
close(f);
fprintf('Wrote %s\n', png);
end

function xz_panel_(ax, r, P, S, pm, sl, cm, ttl, hb0)
x = r.xk; z = r.zk;
ix = x <= r.x_end / 1e3;
P = P(ix, :)' / 1e3; pm = max(pm / 1e3, eps);
if isempty(S)
    imagesc(ax, x(ix), z, P, 'AlphaData', ~isnan(P));
    colormap(ax, cm); clim(ax, [-pm pm]);
else
    S = S(ix, :)';
    imagesc(ax, x(ix), z, S, 'AlphaData', ~isnan(S));
    colormap(ax, flipud(parula)); clim(ax, sl);
end
set(ax, 'YDir', 'normal', 'Color', [0.78 0.78 0.76]);
hold(ax, 'on');
lv = nice_levels_(pm, 8);
if any(abs(P(:)) > 0)
    contour(ax, x(ix), z, P, lv(lv > 0), 'k-', 'LineWidth', 0.8);
    contour(ax, x(ix), z, P, lv(lv < 0), 'k--', 'LineWidth', 0.8);
end
xline(ax, r.x_line / 1e3, '--', 'Color', [0.15 0.15 0.15]);
if ~isempty(hb0)
    hz = hb0(ix); hz(hz >= 0) = 0;                        % land drawn at z = 0
    plot(ax, x(ix), hz, '-', 'Color', [0.85 0.1 0.1], 'LineWidth', 1.6);
end
ylim(ax, [min(z) - 0.5 * abs(z(2) - z(1)), 0]);
xlabel(ax, 'x (km)'); ylabel(ax, 'z (m)');
title(ax, sprintf('%s  (|\\Psi| \\leq %.2f mSv)', strrep(ttl, '_', '\_'), pm), 'FontSize', 9);
end

function hs = shoal_isobaths_(grp)
% the shoal run's bottom, NaN away from the shoal (not > 0.5 m above its twin)
hs = grp{1}.hb;
if isempty(hs), return; end
if numel(grp) == 2 && ~isempty(grp{2}.hb) && isequal(size(grp{2}.hb), size(hs))
    hs(~(hs - grp{2}.hb > 0.5)) = NaN;
end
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
DZ = reshape(dz, 1, 1, []);
H = sum(wet .* DZ, 3);                                   % wet depth (nx, ny)
U = sum(u .* DZ, 3); V = sum(v .* DZ, 3);                % m^2/s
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
    Uy = squeeze(sum(up(:, jk, :) * dy, 2));            % (nx, nz)
    P = zeros(nx, nz);
    P(:, kz) = -cumsum(Uy(:, kz) .* dz(kz)', 2);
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
r.xk = x / 1e3; r.ykm = y / 1e3; r.zk = z;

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
