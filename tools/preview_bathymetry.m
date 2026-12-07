function preview_bathymetry(nc, varargin)
% PREVIEW_BATHYMETRY  compare the model's bottom for several bottom representations
%
%   preview_bathymetry('plots/preview_bathymetry.nc')
%
% Reads the file from tools/preview_bathymetry.jl (Oceananigans' bottom_height
% for each case, built on the grid without running the model) and writes
%   <outdir>/preview_bathymetry_profiles.png   the shoal axis and a cross-axis
%       transect, one flat step per cell, for every case
%   <outdir>/preview_bathymetry_3d.png         3D views of the shoal, side by side
%   <outdir>/preview_bathymetry_<case>.fig     each 3D view, to open in MATLAB
% and prints, over the shoal, the rms and largest departure from the analytic
% bottom and the largest step between neighbouring cells.
%
% For GridFittedBottom the bottom is the face below the lowest wet cell (a
% cell is solid when its centre is at or below bottom_height). For
% PartialCellBottom it is bottom_height itself.
%
% Options: 'outdir' (default: the file's folder), 'cases' (default all but
% raw), 'exag' vertical exaggeration (default 1000), 'xlim', 'ylim' (km) of the
% 3D views (default: x_cape - 10 to + 30, y0 +- 25, from the file), 'x_cut' (km)
% of the transect (default x_cape + 10), 'name' added to the file names
% (default: none), e.g. 'hatteras'.

ip = inputParser;
addParameter(ip, 'outdir', fileparts(nc));
addParameter(ip, 'cases', {'gfb', 'pc05', 'pc02', 'pc01'});
addParameter(ip, 'exag', 1000);
addParameter(ip, 'xlim', []);
addParameter(ip, 'ylim', []);
addParameter(ip, 'x_cut', []);
addParameter(ip, 'name', '');
parse(ip, varargin{:});
o = ip.Results;
if isempty(o.outdir), o.outdir = '.'; end

x = double(ncread(nc, 'x')) / 1e3; y = double(ncread(nc, 'y')) / 1e3;
zf = double(ncread(nc, 'zf')); zf = zf(:)';
dx = x(2) - x(1); dy = y(2) - y(1);
xf = [x - dx / 2; x(end) + dx / 2]; yf = [y - dy / 2; y(end) + dy / 2];
raw = double(ncread(nc, 'raw'));
xc = att_(nc, 'x_cape', 25e3) / 1e3; y0 = att_(nc, 'y0', 60e3) / 1e3;   % the cape's point
if isempty(o.xlim), o.xlim = xc + [-10 30]; end
if isempty(o.ylim), o.ylim = y0 + [-25 25]; end
if isempty(o.x_cut), o.x_cut = xc + 10; end
if isempty(o.name), tag = ''; else, tag = ['_' o.name]; end
[~, j0] = min(abs(y - y0)); [~, ic] = min(abs(x - o.x_cut));

H = struct(); D = struct();
for k = 1:numel(o.cases)
    c = o.cases{k};
    h = double(ncread(nc, c));
    if strcmp(c, 'gfb'), h = gfb_bottom_(h, zf); end
    H.(c) = min(h, 0);
    D.(c) = ncreadatt(nc, c, 'long_name');
end

% over the shoal: where the shoal raises the bottom (Gaussian above 5%), water
reg = x >= o.xlim(1) & x <= o.xlim(2);
inshoal = false(size(raw));
inshoal(reg, abs(y - y0) <= 2.45 * 4.6) = true;
inshoal = inshoal & raw < 0;
fprintf('\nOver the shoal (x %g-%g km, |y - y0| < 11 km, %d cells):\n', o.xlim, nnz(inshoal));
fprintf('%-6s %-34s %10s %10s %12s\n', 'case', '', 'rms(h-raw)', 'max|h-raw|', 'max step (m)');
for k = 1:numel(o.cases)
    c = o.cases{k}; h = H.(c);
    e = h(inshoal) - raw(inshoal);
    sx = abs(diff(h, 1, 1)); sy = abs(diff(h, 1, 2));
    mx = inshoal(1:end-1, :) & inshoal(2:end, :); my = inshoal(:, 1:end-1) & inshoal(:, 2:end);
    st = max([sx(mx); sy(my)]);
    fprintf('%-6s %-34s %10.3f %10.3f %12.3f\n', c, D.(c), sqrt(mean(e .^ 2)), max(abs(e)), st);
end

% ── profiles ──────────────────────────────────────────────────────────────
cols = lines(numel(o.cases));
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1500 900]);
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
pr = {{'x', x, xf, @(h) h(:, j0), sprintf('along the shoal axis, y = %g km', y(j0)), xc + [-5 25]}, ...
      {'y', y, yf, @(h) h(ic, :)', sprintf('across the shoal, x = %g km', x(ic)), [y0 - 15, y0 + 15]}};
for p = 1:2
    for zoom = 0:1
        ax = nexttile(tl); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
        q = pr{p}; s = q{2}; sf = q{3};
        plot(ax, s, q{4}(raw), 'k-', 'LineWidth', 1.2, 'DisplayName', 'analytic');
        for k = 1:numel(o.cases)
            hv = q{4}(H.(o.cases{k}));
            [xs, zs] = cells_(sf, hv);
            plot(ax, xs, zs, '-', 'Color', cols(k, :), 'LineWidth', 1.1, 'DisplayName', strrep(D.(o.cases{k}), '_', '\_'));
        end
        for zz = zf, yline(ax, zz, ':', 'Color', [0.75 0.75 0.75], 'HandleVisibility', 'off'); end
        if zoom
            if p == 1, xlim(ax, xc + [0 20]); ylim(ax, [-14 -4]);
            else, xlim(ax, [y0 - 8, y0 + 8]); ylim(ax, [-24 -6]); end
            title(ax, [q{5} ' (zoom)']);
        else
            xlim(ax, q{6}); ylim(ax, [-30 0]); title(ax, q{5});
            if p == 1, legend(ax, 'Location', 'southwest'); end
        end
        xlabel(ax, [q{1} ' (km)']); ylabel(ax, 'z (m)');
    end
end
title(tl, 'The model''s bottom, one flat step per cell (dotted: the 1 m grid levels)');
png = fullfile(o.outdir, ['preview_bathymetry' tag '_profiles.png']);
exportgraphics(f, png, 'Resolution', 130); close(f);
fprintf('Wrote %s\n', png);

% ── 3D views ──────────────────────────────────────────────────────────────
ix = find(x >= o.xlim(1) & x <= o.xlim(2)); iy = find(y >= o.ylim(1) & y <= o.ylim(2));
fxs = xf(ix(1):ix(end) + 1); fys = yf(iy(1):iy(end) + 1);
if exist('cmocean', 'file') == 2, cw = flipud(cmocean('deep', 255)); else, cw = parula(255); end
zlo = -30; bin = (0 - zlo) / size(cw, 1);
fa = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 600 * numel(o.cases) 600]);
ta = tiledlayout(fa, 1, numel(o.cases), 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:numel(o.cases)
    c = o.cases{k};
    h = H.(c)(ix, iy);
    for target = 1:2
        if target == 1
            fk = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1200 800]); ax = axes(fk);
        else
            ax = nexttile(ta);
        end
        [xs, ys, ZZ] = tiles_(fxs, fys, h);
        CC = ZZ; CC(kron(double(h >= 0), ones(2)) > 0) = zlo - bin / 2;
        hs = surf(ax, xs, ys, ZZ', CC', 'EdgeColor', 'none', 'FaceColor', 'flat');
        colormap(ax, [0.62 0.52 0.38; cw]); clim(ax, [zlo - bin, 0]);
        daspect(ax, [1 1 1000 / o.exag]);
        view(ax, -35, 40); lighting(ax, 'gouraud'); camlight(ax, 'headlight'); material(hs, 'dull');
        axis(ax, 'tight'); grid(ax, 'on'); box(ax, 'on');
        xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)'); zlabel(ax, 'z (m)');
        title(ax, sprintf('%s (exaggeration %g)', D.(c), o.exag), 'Interpreter', 'none');
        if target == 1
            cb = colorbar(ax); cb.Limits = [zlo 0]; cb.Label.String = 'bottom (m)';
            figf = fullfile(o.outdir, sprintf('preview_bathymetry%s_%s.fig', tag, c));
            set(fk, 'CreateFcn', 'set(gcbo, ''Visible'', ''on'')');   % drawn hidden here; shown when opened
            savefig(fk, figf, 'compact'); close(fk);
            fprintf('Wrote %s\n', figf);
        end
    end
end
png = fullfile(o.outdir, ['preview_bathymetry' tag '_3d.png']);
exportgraphics(fa, png, 'Resolution', 110); close(fa);
fprintf('Wrote %s\n', png);
end

function v = att_(nc, name, default)
try, v = double(ncreadatt(nc, '/', name)); catch, v = default; end
end

function h = gfb_bottom_(hb, zf)
% GridFittedBottom: the bottom face of the lowest cell whose centre is above hb
zc = (zf(1:end-1) + zf(2:end)) / 2;
h = zeros(size(hb));
for n = 1:numel(hb)
    k = find(zc > hb(n), 1);
    if isempty(k), h(n) = 0; else, h(n) = zf(k); end
end
end

function [xs, zs] = cells_(sf, hv)
% a flat step per cell, with vertical jumps at the faces
n = numel(hv);
xs = reshape([sf(1:n)'; sf(2:n+1)'], [], 1);
zs = reshape([hv(:)'; hv(:)'], [], 1);
end

function [xs, ys, ZZ] = tiles_(xf, yf, h)
nx = numel(xf) - 1; ny = numel(yf) - 1;
xs = reshape([xf(1:nx)'; xf(2:nx+1)'], [], 1);
ys = reshape([yf(1:ny)'; yf(2:ny+1)'], [], 1);
ZZ = kron(h, ones(2));
end
