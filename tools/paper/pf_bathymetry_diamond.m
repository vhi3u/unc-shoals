function pf_bathymetry_diamond(varargin)
% pf_bathymetry_diamond(...)   the model bottom against Diamond Shoals, Cape Hatteras (SI)
%
% The reference run ('ref') from the sweep table with ps_zbot, and GEBCO 2026,
% smoothed 1 km, turned so that the shoal's axis runs along +x and the cape
% point lies on the model's coast: x = 0, y = y0. No model output needed.
%   top      depth maps, the same axes and colours: Diamond Shoals, the model
%   bottom   along the shoal axis: GEBCO, the reference, and the reference with
%            L_S = 'Ls' (the swept length nearest the real one)
%            across the shoal, 'xs' km from the coast: GEBCO, the reference
% The axis is the bearing from the cape point with the shallowest mean bottom
% 2-17 km out. The log has that bearing, the depths along the axis, and the
% Gaussian half-width sigma fitted across the real shoal at several distances.
% Options: as ps_config, and 'ref', 'Ls' (km, 20), 'xs' (km, 10), 'file' (GEBCO),
% 'cape' ([lon lat]). Writes pf_bathymetry_diamond.png.

here = fileparts(mfilename('fullpath'));
ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'ref', '');   % '' = the cluster's reference
addParameter(ip, 'Ls', 20);
addParameter(ip, 'xs', 10);
addParameter(ip, 'file', fullfile(here, '..', '..', 'GEBCO_01_Dec_2026_a0dfba029c18', 'gebco_2026_n36.0_s32.0_w-79.0_e-74.0.nc'));
addParameter(ip, 'cape', [-75.525078, 35.221512]);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
if isempty(o.ref), o.ref = c.ref; end
p = ps_bottom(c, o.ref); y0 = p.y0;
pL = p; pL.Ls = o.Ls; pL.crest_length = p.x_ramp + o.Ls - p.taper_length;

% ── GEBCO on the model's axes ──────────────────────────────────────────
[F, F0] = gebco_(o.file, o.cape);                  % smoothed, and as it is (for the coastline)
turn = @(F, az, s, n) F(s * cosd(az) + n * cosd(az - 90), s * sind(az) + n * sind(az - 90));
at = @(az, s, n) turn(F, az, s, n);
azs = 110:0.5:160; crest = arrayfun(@(a) mean(at(a, 2:0.1:17, 0 * (2:0.1:17))), azs);
[~, i] = max(crest); az = azs(i);
real_ = @(x, y) at(az, x, y - y0);                 % +y is to the left of +x, as in the model

% ── numbers for the text ───────────────────────────────────────────────
fprintf('\npf_bathymetry_diamond: shoal axis %.1f deg from north\n', az);
xk = [2 5 10 15 20 25 30];
fprintf('  x (km)          %s\n', sprintf('%8g', xk));
fprintf('  GEBCO, axis (m) %s\n', sprintf('%8.1f', real_(xk, y0 + 0 * xk)));
fprintf('  model, ref (m)  %s\n', sprintf('%8.1f', ps_zbot(p, xk, y0 + 0 * xk)));
fprintf('  model, L_S %g   %s\n', o.Ls, sprintf('%8.1f', ps_zbot(pL, xk, y0 + 0 * xk)));
nn = -15:0.1:15; sg = [];
for x = 6:2:14
    z = real_(x + 0 * nn, y0 + nn);
    g = @(q) q(1) + q(2) * exp(-(nn - q(3)) .^ 2 / (2 * q(4) ^ 2));
    q = fminsearch(@(q) sum((g(q) - z) .^ 2), [-25 15 0 5], optimset('MaxFunEvals', 4000, 'MaxIter', 4000));
    fprintf('  across, x = %2g km: sigma %.1f km, crest %.1f m, shelf %.1f m, centre %+.1f km, rms %.1f m\n', ...
            x, abs(q(4)), q(1) + q(2), q(1), q(3), sqrt(mean((g(q) - z) .^ 2)));
    sg(end+1) = abs(q(4)); %#ok<AGROW>
end
fprintf('  sigma: median %.1f km (model %.1f)\n', median(sg), p.sigma);

% ── figure ─────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [40 40 1500 1300], 'Visible', 'off');
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
cref = [0.84 0.10 0.11]; cL = [0.00 0.35 0.80]; hd = p.h_deep;
xm = -15:0.25:75; ym = y0 + (-40:0.25:40); [X, Y] = ndgrid(xm, ym);
Zr = real_(X, Y); if any(isnan(Zr(:))), warning('GEBCO does not cover the whole map'); end
Zm = ps_zbot(p, X, Y); Zm(X < 0) = 1;
Lr = turn(F0, az, X, Y - y0);                      % land and coastline: unsmoothed, or the barrier islands drown
maps = {Zr, 'Diamond Shoals (GEBCO)', 'k', Lr; Zm, sprintf('Model: Z_S = %g m, L_S = %g km', p.Zs, p.Ls), cref, Zm};
for k = 1:2
    ax = nexttile(tl); hold(ax, 'on'); Z = maps{k, 1};
    L = maps{k, 4};
    D = max(-Z, 0); D(L >= 0) = NaN;
    set(ax, 'Color', S.sand);
    hp = pcolor(ax, xm, ym, D'); set(hp, 'EdgeColor', 'none', 'FaceColor', 'interp'); set(ax, 'YDir', 'normal');
    contour(ax, xm, ym, Z', [-10 -20 -30 -40], 'Color', S.iso, 'LineWidth', 0.7);
    contour(ax, xm, ym, L', [0 0], 'k', 'LineWidth', 1);
    plot(ax, [0 60], [y0 y0], '-', 'Color', maps{k, 3}, 'LineWidth', 2);
    plot(ax, [o.xs o.xs], y0 + [-20 20], '--', 'Color', maps{k, 3}, 'LineWidth', 2);
    axis(ax, 'equal'); xlim(ax, xm([1 end])); ylim(ax, ym([1 end]));
    colormap(ax, S.deep); clim(ax, [0 -hd]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)', 'title', maps{k, 2});
    if k == 1                                      % north on the turned map
        d = [cosd(az) cosd(az - 90)] * 11; b = [64 y0 + 27];
        quiver(ax, b(1), b(2), d(1), d(2), 0, 'Color', 'w', 'LineWidth', 2.5, 'MaxHeadSize', 0.8);
        text(ax, b(1) + 1.35 * d(1), b(2) + 1.35 * d(2), 'N', 'Color', 'w', 'FontSize', S.fs_text, ...
             'FontWeight', 'bold', 'HorizontalAlignment', 'center');
    end
end
cb = colorbar(ax); cb.FontSize = S.fs_cb; cb.Label.String = 'Depth (m)'; cb.Label.FontSize = S.fs_cb;

x = 0:0.05:75; yy = y0 + 0 * x;
ax = nexttile(tl); hold(ax, 'on');
plot(ax, x, min(real_(x, yy), 0), 'k-', 'LineWidth', 2.8, 'DisplayName', 'Diamond Shoals');
plot(ax, x, ps_zbot(pL, x, yy), '-', 'Color', cL, 'LineWidth', 2.4, 'DisplayName', sprintf('Model, L_S = %g km', o.Ls));
plot(ax, x, ps_zbot(p, x, yy), '-', 'Color', cref, 'LineWidth', 2.4, 'DisplayName', sprintf('Model, L_S = %g km (ref)', p.Ls));
xlim(ax, [0 75]); ylim(ax, [hd - 5 2]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'z (m)', 'title', 'Along the shoal axis');
legend(ax, 'Location', 'northeast', 'FontSize', S.fs_small, 'Box', 'off');

y = y0 + (-25:0.05:25);
ax = nexttile(tl); hold(ax, 'on');
plot(ax, y, real_(o.xs + 0 * y, y), 'k-', 'LineWidth', 2.8, 'DisplayName', 'Diamond Shoals');
plot(ax, y, ps_zbot(p, o.xs + 0 * y, y), '-', 'Color', cref, 'LineWidth', 2.4, ...
     'DisplayName', sprintf('Model, \\sigma = %g km', p.sigma));
xlim(ax, y([1 end])); ylim(ax, [-35 2]);
ps_axes(ax, S, 'xlabel', 'y (km)', 'ylabel', 'z (m)', 'title', sprintf('Across the shoal, x = %g km', o.xs));
legend(ax, 'Location', 'northeast', 'FontSize', S.fs_small, 'Box', 'off');
ps_save(f, c, 'pf_bathymetry_diamond', S);
end

function [F, F0] = gebco_(file, cape)
% elevation as F(km north, km east) of the cape point: F smoothed 1 km (Gaussian), F0 not
lon = double(ncread(file, 'lon')); lat = double(ncread(file, 'lat'));
ky = 6371 * pi / 180; kx = ky * cosd(cape(2));
i = find(abs(lon - cape(1)) * kx < 120); j = find(abs(lat - cape(2)) * ky < 120);
Z = double(ncread(file, 'elevation', [i(1) j(1)], [numel(i) numel(j)]))';
g_ = {(lat(j) - cape(2)) * ky, (lon(i) - cape(1)) * kx};
F0 = griddedInterpolant(g_, Z, 'linear', 'none');
g = @(d) exp(-(-ceil(3 / d):ceil(3 / d)) .^ 2 * d ^ 2 / 2);
gx = g(kx * (lon(2) - lon(1))); gy = g(ky * (lat(2) - lat(1)));
Z = conv2(gy, gx, Z, 'same') ./ conv2(gy, gx, ones(size(Z)), 'same');
F = griddedInterpolant(g_, Z, 'linear', 'none');
end
