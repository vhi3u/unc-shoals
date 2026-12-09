function T = surface_ripples(runs, varargin)
% T = surface_ripples(runs, ...)
%
% How big, and how long, are the ripples in the surface vorticity offshore?
% From the surface slice top_*.nc (u_c, v_c, Ro) in a box offshore of the jet
% and downstream of the shoal (default x 60-92 km, y 100-135 km), every
% snapshot of the last 'last' days:
%   Ro_rms   rms of Ro = vorticity / f in the box: what makes the Ro panel busy
%   U_rms    rms surface speed in the box (cm/s), for scale
%   rip      rms velocity at scales below 'ripple_km' (cm/s): u and v minus a
%            'ripple_km'-wide running mean (2-D box filter), over the box less
%            half a filter width at each edge. The ripples' own speed.
%   rip_KE   their share of the box's kinetic energy (u'^2 + v'^2 over u^2 + v^2)
% and, from the spectrum of Ro along x (each row) and along y (each column),
% detrended and Hann-windowed, averaged over rows/columns and snapshots:
%   grid_x/y share of the variance at wavelengths below 4 dx (white noise: 50%)
%   lam_x/y  wavelength of the spectral peak (km), between 4 dx and a third of
%            the box: the ripples' wavelength across and along the shelf
% A spectrum that rises toward 2 dx is grid noise; a peak at a few km that
% falls off before 4 dx is a resolved wave or eddy field.
%
%   surface_ripples({'preprod_test2_east/PT2E_Zs0_L10', 'preprod_test2_east/PT2E_cape'})
%   surface_ripples({'PT2E_Zs0_L10', 'RG_z2_ofs_shoal'}, 'box', [60 92 100 135], 'last', 25)
%
% Runs are found as in locate_extremes (label, cluster/label, folder or path).
% Options: 'box' [x0 x1 y0 y1] km, 'last' days (25), 'ripple_km' (5),
% 'root', 'name' (default: the labels joined), 'outdir' (the repo's plots/).
% Writes <outdir>/surface_ripples_<name>.png: Ro in the box in the last
% snapshot, one panel per run, and the mean Ro spectra along x and along y.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'box', [60 92 100 135]);
addParameter(ip, 'last', 25);
addParameter(ip, 'ripple_km', 5);
addParameter(ip, 'name', '');
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
nr = numel(runs);

R = cell(nr, 1);
for r = 1:nr
    R{r} = one_(find_run_(runs{r}, o.root), o);
end
labels = cellfun(@(s) s.label, R, 'UniformOutput', false);
if isempty(o.name), o.name = strjoin(labels, '_'); end

col = @(f) cellfun(@(s) s.(f), R);
T = table(labels, col('dx'), col('Ro_rms'), col('U_rms'), col('rip'), col('rip_KE'), ...
          col('grid_x'), col('lam_x'), col('grid_y'), col('lam_y'), col('nsnap'), ...
          'VariableNames', {'run', 'dx', 'Ro_rms', 'U_rms', 'rip', 'rip_KE', 'grid_x', 'lam_x', 'grid_y', 'lam_y', 'snaps'});
b = o.box;
fprintf('\nSurface ripples: x = %g-%g km, y = %g-%g km, last %g days; ripples = scales below %g km\n', ...
        b, o.last, o.ripple_km);
fprintf('%-26s %5s | %7s %7s | %7s %7s | %7s %7s %7s %7s | %5s\n', 'run', 'dx', 'Ro_rms', 'U_rms', ...
        'rip', 'rip_KE', 'grid_x', 'lam_x', 'grid_y', 'lam_y', 'snaps');
fprintf('%s\n', repmat('-', 1, 110));
for r = 1:nr
    s = R{r};
    fprintf('%-26s %5.0f | %7.3f %7.2f | %7.2f %6.1f%% | %6.1f%% %7.2f %6.1f%% %7.2f | %5d\n', s.label, s.dx, ...
            s.Ro_rms, s.U_rms, s.rip, 100 * s.rip_KE, 100 * s.grid_x, s.lam_x, 100 * s.grid_y, s.lam_y, s.nsnap);
end
fprintf(['\nRo_rms: rms vorticity / f. U_rms: rms surface speed (cm/s). rip: rms velocity at scales below %g km (cm/s);\n' ...
         'rip_KE: its share of the box KE. grid_x/y: share of the Ro variance below 4 dx along x / y (white noise: 50%%).\n' ...
         'lam_x/y: peak wavelength of Ro (km) along x / y, between 4 dx and a third of the box.\n'], o.ripple_km);

% ── figure ───────────────────────────────────────────────────────────────
nc = max(nr, 2);
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 360 * nc 820]);
tl = tiledlayout(f, 2, nc, 'TileSpacing', 'compact', 'Padding', 'compact');
for r = 1:nr
    s = R{r}; ax = nexttile(tl, r);
    imagesc(ax, s.x, s.y, s.Rolast'); set(ax, 'YDir', 'normal'); axis(ax, 'image');
    clim(ax, [-1 1] * max(0.05, 3 * s.Ro_rms)); colormap(ax, redblue_());
    title(ax, {strrep(s.label, '_', '\_'), sprintf('Ro, day %.1f', s.tlast)}); xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)');
    colorbar(ax);
end
dirs = {'x', 'y'};
for k = 1:2
    ax = nexttile(tl, nc + k); hold(ax, 'on');
    h = gobjects(nr, 1); pmax = 0;
    for r = 1:nr
        s = R{r}; P = s.(['P' dirs{k}]); pmax = max(pmax, max(P));
        h(r) = loglog(ax, 1 ./ s.(['k' dirs{k}]), P, 'LineWidth', 1.3, 'DisplayName', strrep(s.label, '_', '\_'));
    end
    if pmax > 0, ylim(ax, [pmax * 1e-6, pmax * 3]); end
    set(ax, 'XScale', 'log', 'YScale', 'log', 'XDir', 'reverse'); grid(ax, 'on');
    xline(ax, 4 * R{1}.dx / 1e3, 'k:', '4 dx'); xline(ax, o.ripple_km, 'k--', sprintf('%g km', o.ripple_km));
    xlabel(ax, sprintf('wavelength along %s (km)', dirs{k})); ylabel(ax, 'Ro power density');
    title(ax, sprintf('Ro spectrum along %s', dirs{k}));
    if k == 1, legend(ax, h, 'Location', 'southwest'); end
end
title(tl, {sprintf('Surface ripples, x %g-%g km, y %g-%g km, last %g days', b, o.last), ' '});
if ~isfolder(o.outdir), mkdir(o.outdir); end
png = fullfile(char(java.io.File(o.outdir).getCanonicalPath()), ['surface_ripples_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 110); close(f);
fprintf('Wrote %s\n', png);
end

% ── one run ──────────────────────────────────────────────────────────────
function s = one_(d, o)
[~, folder] = fileparts(d);
s.label = regexprep(folder, '^sweep_\d+_', '');
ftop = dir(fullfile(d, 'top_*.nc')); ftop = fullfile(d, ftop(1).name);
x = double(rd_(ftop, {'x_caa', 'xC'})) / 1e3; y = double(rd_(ftop, {'y_aca', 'yC'})) / 1e3;
t = double(ncread(ftop, 'time')) / 86400;
ix = find(x >= o.box(1) & x <= o.box(2)); jy = find(y >= o.box(3) & y <= o.box(4));
if numel(ix) < 16 || numel(jy) < 16, error('surface_ripples: the box holds too few cells'); end
land = double(ncread(ftop, 'bottom_height', [ix(1) jy(1)], [numel(ix) numel(jy)])) >= 0;
if any(land(:)), warning('surface_ripples: %s: the box has %d land cells; they count as 0', s.label, nnz(land)); end
dx = (x(2) - x(1)) * 1e3; dy = (y(2) - y(1)) * 1e3;
s.dx = dx; s.x = x(ix); s.y = y(jy);
use = find(t > 0 & t >= t(end) - o.last + 1e-6); if isempty(use), use = numel(t); end
s.nsnap = numel(use); s.tlast = t(use(end));
nx = numel(ix); ny = numel(jy);
vu = pick_(ftop, {'u_c', 'u'}); vv = pick_(ftop, {'v_c', 'v'});
wx = max(1, round(o.ripple_km * 1e3 / dx)); wy = max(1, round(o.ripple_km * 1e3 / dy));
hx = ceil(wx / 2); hy = ceil(wy / 2);
inner = false(nx, ny); inner(hx + 1:nx - hx, hy + 1:ny - hy) = true;
if ~any(inner(:)), error('surface_ripples: the box is narrower than ripple_km'); end
acc = struct('Ro2', 0, 'U2', 0, 'rip2', 0, 'n', 0, 'ni', 0, 'Px', 0, 'Py', 0);
for n = use(:)'
    rd = @(v) double(ncread(ftop, v, [ix(1) jy(1) 1 n], [nx ny 1 1]));
    Ro = rd('Ro'); u = rd(vu); v = rd(vv);
    Ro(land) = 0; u(land) = 0; v(land) = 0;
    acc.Ro2 = acc.Ro2 + sum(Ro(:) .^ 2); acc.n = acc.n + numel(Ro);
    ub = movmean(movmean(u, wx, 1), wy, 2); vb = movmean(movmean(v, wx, 1), wy, 2);
    up = u - ub; vp = v - vb;
    acc.U2 = acc.U2 + sum(u(inner) .^ 2 + v(inner) .^ 2);
    acc.rip2 = acc.rip2 + sum(up(inner) .^ 2 + vp(inner) .^ 2); acc.ni = acc.ni + nnz(inner);
    [kx, Px] = spec_(Ro, dx); [ky, Py] = spec_(Ro', dy);
    acc.Px = acc.Px + Px; acc.Py = acc.Py + Py;
    Rolast = Ro;
end
m = numel(use);
s.Ro_rms = sqrt(acc.Ro2 / acc.n);
s.U_rms = 100 * sqrt(acc.U2 / acc.ni);
s.rip = 100 * sqrt(acc.rip2 / acc.ni);
s.rip_KE = acc.rip2 / max(acc.U2, eps);
s.kx = kx(2:end) * 1e3; s.Px = acc.Px(2:end) / m;           % cycles per km
s.ky = ky(2:end) * 1e3; s.Py = acc.Py(2:end) / m;
[s.grid_x, s.lam_x] = stats_(s.kx, s.Px, dx, nx);
[s.grid_y, s.lam_y] = stats_(s.ky, s.Py, dy, ny);
s.Rolast = Rolast;
end

% one-sided power density along dim 1, mean over columns; detrended, Hann
function [k, P] = spec_(A, d)
n = size(A, 1); n = n - mod(n, 2); A = A(1:n, :);
A = detrend(A);
w = 0.5 - 0.5 * cos(2 * pi * (0:n - 1)' / n);
F = fft(A .* w);
P = 2 * d * mean(abs(F(1:n / 2 + 1, :)) .^ 2, 2) / sum(w .^ 2);   % sum(P) / (n d) = variance
k = (0:n / 2)' / (n * d);                                     % cycles per m
end

function [g, lam] = stats_(k, P, d, n)
lam_km = 1 ./ k;
g = sum(P(lam_km < 4 * d / 1e3)) / max(sum(P), eps);
ok = lam_km >= 4 * d / 1e3 & lam_km <= n * d / 1e3 / 3;
if any(ok)
    kk = find(ok); [~, i] = max(P(kk)); lam = lam_km(kk(i));
else
    lam = NaN;
end
end

function c = redblue_()
m = 128; a = linspace(0, 1, m)';
c = [[a a ones(m, 1)]; [ones(m, 1) flipud(a) flipud(a)]];
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('surface_ripples: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);                       % cluster/label
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));  c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
    name = lab;
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]); c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c), error('surface_ripples: no run folder matching "%s" under %s', name, root); end
if numel(c) > 1
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('surface_ripples: "%s" is ambiguous; pass a full path', name);
end
d = fullfile(c.folder, c.name);
end

function d = rd_(f, names)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
error('surface_ripples: none of {%s} in %s', strjoin(names, ', '), f);
end
