function T = eke_resolution(runs, varargin)
% EKE_RESOLUTION  is EKE converged? The same runs at two resolutions, by region
%
%   T = eke_resolution({'DSX_summer_250_shoal', 'DSX_summer_250_cape'; ...
%                       'DSX_summer_125_shoal', 'DSX_summer_125_cape'}, 'last', 10)
%
% runs: one row per resolution, {shoal, cape-only twin} (or one column, no
% twins). Labels are found as cape_transport finds them (a label, cluster/label
% or a path, under the sweep_output root). Reads time_avg_3d_*.nc and
% sweep_metadata_*.nc.
%
% EKE = 0.5 (<uu> - <u>^2 + <vv> - <v>^2 + <ww> - <w>^2) over the records
% ending in the last 'last' days, as cape_transport does (each record's own
% second moments, so fluctuations inside a record count). Wet cells: nonzero
% velocity variance. Per run, depth-integrated EKE averaged over area
% (m^3/s^2) in:
%   lee       the shelf, x < the break (jet_xs), y0 .. Ly - strip
%   upstream  the shelf, x < the break, strip .. y0
%   offshore  x > the break (to Lx - 5 km), strip .. Ly - strip
%   all       x < Lx - 5 km, strip .. Ly - strip
% and depth-mean EKE on the shelf-break line (m^2/s^2), strip .. Ly - strip.
% With twins, also shoal minus cape. Writes <outdir>/eke_resolution_<name>.png:
% depth-mean EKE maps (log), one column per run.
%
% 125 m resolves eddies 250 m cannot, so some rise in EKE is expected; the
% question is how much, and whether the shoal-minus-cape differences and
% their ranking hold.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'last', 10);
addParameter(ip, 'strip', 20);                  % km, the y sponge strips
addParameter(ip, 'name', 'res');
addParameter(ip, 'outdir', fullfile(here, 'plots'));
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if isvector(runs) && size(runs, 2) ~= 2 && size(runs, 1) == 1, runs = runs(:); end

R = cell(size(runs));
for k = 1:numel(runs)
    R{k} = one_(find_run_(runs{k}, o.root), o);
    fprintf('%-28s dx %4.0f m, days %5.1f-%5.1f: lee %.3g, upstream %.3g, offshore %.3g, all %.3g m^3/s^2; line %.3g m^2/s^2\n', ...
            R{k}.label, R{k}.dx, R{k}.days, R{k}.lee, R{k}.up, R{k}.off, R{k}.all, R{k}.line);
end

rr = R'; rr = rr(:);
col = @(f) cellfun(f, rr);
T = table(cellfun(@(r) r.label, rr, 'UniformOutput', false), col(@(r) r.dx), col(@(r) r.lee), col(@(r) r.up), ...
          col(@(r) r.off), col(@(r) r.all), col(@(r) r.line), ...
          'VariableNames', {'run', 'dx_m', 'lee', 'upstream', 'offshore', 'all', 'line'});
fprintf('\nDepth-integrated EKE averaged over area (m^3/s^2); line: depth-mean EKE on the shelf break (m^2/s^2)\n');
disp(T);
if size(runs, 2) == 2
    fprintf('Shoal minus cape (the shoal''s added EKE):\n');
    fprintf('%-28s %7s %10s %10s %10s %10s %10s\n', 'shoal', 'dx', 'lee', 'upstream', 'offshore', 'all', 'line');
    for p = 1:size(runs, 1)
        a = R{p, 1}; b = R{p, 2};
        fprintf('%-28s %7.0f %10.3g %10.3g %10.3g %10.3g %10.3g\n', a.label, a.dx, a.lee - b.lee, a.up - b.up, ...
                a.off - b.off, a.all - b.all, a.line - b.line);
    end
end
if size(runs, 1) >= 2
    fprintf('\nRatio, row %d over row 1 (e.g. 125 m / 250 m):\n', size(runs, 1));
    for c = 1:size(runs, 2)
        a = R{end, c}; b = R{1, c};
        fprintf('%-28s lee %5.2f  upstream %5.2f  offshore %5.2f  all %5.2f  line %5.2f\n', a.label, ...
                a.lee / b.lee, a.up / b.up, a.off / b.off, a.all / b.all, a.line / b.line);
    end
    if size(runs, 2) == 2
        d = @(p, f) R{p, 1}.(f) - R{p, 2}.(f);
        fprintf('%-28s lee %5.2f  upstream %5.2f  offshore %5.2f  all %5.2f  line %5.2f\n', 'shoal - cape', ...
                d(size(runs, 1), 'lee') / d(1, 'lee'), d(size(runs, 1), 'up') / d(1, 'up'), ...
                d(size(runs, 1), 'off') / d(1, 'off'), d(size(runs, 1), 'all') / d(1, 'all'), ...
                d(size(runs, 1), 'line') / d(1, 'line'));
    end
end

% ── maps ─────────────────────────────────────────────────────────────────
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 420 * numel(rr) 760]);
tl = tiledlayout(f, 1, numel(rr), 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:numel(rr)
    r = rr{k}; ax = nexttile(tl);
    imagesc(ax, r.x / 1e3, r.y / 1e3, log10(max(r.map', 1e-7)));
    set(ax, 'YDir', 'normal'); axis(ax, 'image'); clim(ax, [-5 -1.5]); colormap(ax, turbo);
    hold(ax, 'on');
    xline(ax, r.xb / 1e3, 'w--'); yline(ax, r.y0 / 1e3, 'w:');
    title(ax, sprintf('%s', strrep(r.label, '_', '\_'))); xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)');
end
cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'log_{10} depth-mean EKE (m^2/s^2)';
title(tl, sprintf('depth-mean EKE over the last %g days; dashed: the shelf break, dotted: y0', o.last));
if ~isfolder(o.outdir), mkdir(o.outdir); end
png = fullfile(o.outdir, sprintf('eke_resolution_%s.png', o.name));
exportgraphics(f, png, 'Resolution', 110); close(f);
fprintf('Wrote %s\n', png);
end

function r = one_(d, o)
[~, folder] = fileparts(d);
r.label = regexprep(folder, '^sweep_\d+_', '');
fa = dir(fullfile(d, 'time_avg_3d_*.nc')); fm = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(fa), error('eke_resolution: %s has no time_avg_3d_*.nc', d); end
fa = fullfile(d, fa(1).name);
x = double(rd_(fa, {'x_caa', 'xC', 'xc'})); y = double(rd_(fa, {'y_aca', 'yC', 'yc'}));
z = double(rd_(fa, {'z_aac', 'zC', 'zc'}));
dz = double(rd_(fa, {'Δz_aac'}, [])); if isempty(dz), dz = gradient(z); end
nx = numel(x); ny = numel(y); nz = numel(z);
r.dx = x(2) - x(1); dy = y(2) - y(1);
ta = double(ncread(fa, 'time')); td = ta / 86400;
use = find(ta > 0 & td >= td(end) - o.last + 1e-6); if isempty(use), use = numel(ta); end
r.days = [td(use(1)), td(use(end))];
Lx = max(x) + r.dx / 2; Ly = max(y) + dy / 2;
r.y0 = Ly / 2; r.xb = 47e3;
if ~isempty(fm)
    fm = fullfile(d, fm(1).name);
    r.y0 = gatt_(fm, 'shoal_y0', r.y0); r.xb = gatt_(fm, 'jet_xs', r.xb);
end
nm = @(c) pick_(fa, c);
vn = {nm({'u_c', 'u'}), nm({'v_c', 'v'}), nm({'w_c', 'w'}); nm({'uu'}), nm({'vv'}), nm({'ww'})};
E = zeros(nx, ny); Hw = zeros(nx, ny);              % depth-integrated EKE, wet depth
t0 = min(use); nt = max(use) - t0 + 1; sel = use - t0 + 1;
for k = 1:nz
    ek = zeros(nx, ny); wet = false(nx, ny);
    for c = 1:3
        m1 = slab_(fa, vn{1, c}, k, t0, nt, nx, ny); m2 = slab_(fa, vn{2, c}, k, t0, nt, nx, ny);
        m1 = m1(:, :, sel); m2 = m2(:, :, sel);
        ek = ek + 0.5 * (mean(m2, 3) - mean(m1, 3) .^ 2);
        if c < 3, wet = wet | any(m2 > 0, 3); end
    end
    E = E + max(ek, 0) .* wet * dz(k); Hw = Hw + wet * dz(k);
end
r.map = E ./ max(Hw, eps); r.map(Hw == 0) = NaN;
r.x = x; r.y = y;
s = o.strip * 1e3;
[X, Y] = ndgrid(x, y);
box = @(m) sum(E(m)) / max(nnz(m), 1);             % per unit area, dry cells count as zero EKE
inY = Y >= s & Y <= Ly - s; inX = X <= Lx - 5e3;
r.lee = box(X < r.xb & Y >= r.y0 & Y <= Ly - s & Hw > 0);
r.up = box(X < r.xb & Y >= s & Y < r.y0 & Hw > 0);
r.off = box(X >= r.xb & inX & inY & Hw > 0);
r.all = box(inX & inY & Hw > 0);
[~, ix] = min(abs(x - r.xb)); jy = y >= s & y <= Ly - s;
r.line = sum(E(ix, jy)) / max(sum(Hw(ix, jy)), eps);
end

function a = slab_(f, v, k, t0, nt, nx, ny)
a = reshape(double(ncread(f, v, [1 1 k t0], [nx ny 1 nt])), nx, ny, nt);
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]); c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c), error('eke_resolution: no run folder matching "%s" under %s', name, root); end
if numel(c) > 1
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('eke_resolution: "%s" is ambiguous; pass a full path', name);
end
d = fullfile(c.folder, c.name);
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name); if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('eke_resolution: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
if nargin > 2, d = default; return; end
error('eke_resolution: none of {%s} in %s', strjoin(names, ', '), f);
end
