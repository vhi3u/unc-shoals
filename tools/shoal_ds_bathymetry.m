function shoal_ds_bathymetry(varargin)
% shoal_ds_bathymetry(...)   the shoal_ds bottom against real Diamond Shoals and the old shoal
%
% The bottom of params_shoal_ds.toml (capeprofile_bottom, no land cape: a
% Diamond Shoals-sized shoal on a straight coast), drawn against GEBCO 2026
% (smoothed 1 km, as capeprofile_vs_gebco.m) and the old reference shoal of
% params_shoal_ref.toml (shoal_bathymetry.m):
%   plan view     depth (m) with isobaths, the analysis window (x <= 35 km,
%                 between the 20 km strips), the break dashed
%   along axis    from the coast (model) / the cape point (real, along 132.5 deg)
%   across        8 km out, against the distance from the shoal's axis
%   shelf         away from the shoal (model y = 140 km; real 25 km N and W of
%                 the cape)
% The log prints the measured values (as capeprofile_vs_gebco's table).
% Writes plots/shoal_ds/shoal_ds_bathymetry.png and pdfs/shoal_ds_bathymetry.pdf.
% Options: 'file', 'file_south' (GEBCO), 'outdir'.

here = fileparts(mfilename('fullpath'));
ip = inputParser;
addParameter(ip, 'file', fullfile(here, '..', 'GEBCO_27_Nov_2026_00de4bdb7f16', 'gebco_2026_n36.0095_s35.007_w-76.0_e-75.0.nc'));
addParameter(ip, 'file_south', fullfile(here, '..', 'GEBCO_01_Dec_2026_a0dfba029c18', 'gebco_2026_n36.0_s32.0_w-79.0_e-74.0.nc'));
addParameter(ip, 'outdir', fullfile(here, '..', 'plots', 'shoal_ds'));
parse(ip, varargin{:}); o = ip.Results;
fs = 18; lw = 2.5;

% ── the model bottoms ───────────────────────────────────────────────────
R = read_sweep_table(fullfile(here, '..', 'src', 'sweep', 'params_shoal_ds.toml'));
km = 1e-3;
p = struct('Zs', R.Zs, 'tip_depth', R.tip_depth, 'crest_length', R.crest_length * km, ...
           'shoulder_length', R.shoulder_length * km, 'taper_length', R.taper_length * km, ...
           'sigma', R.sigma * km, 'Zsh', R.Zsh, 'shoreface_L', R.shoreface_L * km, ...
           'break_distance', R.break_distance * km, 'rise_width', R.rise_width * km, 'h_deep', R.h_deep, ...
           'cape_length', R.cape_length * km, 'cape_angle', R.cape_angle, 'y0', R.shoal_y0 * km);
new = @(x, y) capeprofile_bottom(x, y, p);                            % km in, m out
Q = read_sweep_table(fullfile(here, '..', 'src', 'sweep', 'params_shoal_ref.toml'));
q = struct('Zs', Q.Zs, 'shoal_length', Q.shoal_length, 'sigma', Q.sigma, 'Zsh', Q.Zsh, ...
           'shelf_break_end', Q.shelf_break_end, 'rise_mid', Q.rise_mid, 'rise_width', Q.rise_width, ...
           'h_deep', Q.h_deep, 'Ly', Q.Ly, 'shoal_y0', Q.shoal_y0);
old = @(x, y) shoal_bathymetry(x * 1e3, y * 1e3, q);                  % km in, m out
y0n = p.y0; y0o = q.shoal_y0 * km;

% ── real bottom, km east/north of the cape point ─────────────────────────
lon0 = -75.525078; lat0 = 35.221512; az = 132.5;
kx = 6371 * cosd(lat0) * pi / 180; ky = 6371 * pi / 180;
xe = -40:0.25:45; yn = -45:0.25:35;
[XE, YN] = meshgrid(xe, yn);
Zr = sample_(o.file, lon0 + XE / kx, lat0 + YN / ky, kx, ky);
if isfile(o.file_south)
    Z2 = sample_(o.file_south, lon0 + XE / kx, lat0 + YN / ky, kx, ky);
    Zr(isnan(Zr)) = Z2(isnan(Zr));
end
Zr(Zr > 0) = 0;
Fr = griddedInterpolant({yn, xe}, Zr);
es = [sind(az) cosd(az)]; en = [sind(az - 90) cosd(az - 90)];
real_sn = @(s, n) reshape(Fr(s(:) * es(2) + n(:) * en(2), s(:) * es(1) + n(:) * en(1)), size(s));

% ── measured values ─────────────────────────────────────────────────────
sv = 0:0.05:70;                                        % to 70 km: the old shoal reaches -30 m near 60 km
za = real_sn(sv, 0 * sv); zn = new(sv, y0n + 0 * sv); zo = old(sv, y0o + 0 * sv);
at = @(z, v) sv(find(sv > 1 & z < v, 1));
fprintf('shoal_ds_bathymetry: along the shoal axis (real from the cape point, models from the coast)\n');
fprintf('  %-28s %10s %10s %10s\n', '', 'real', 'shoal_ds', 'shoal_ref');
fprintf('  %-28s %10.1f %10.1f %10.1f\n', 'depth at 3 km (m)', interp1(sv, za, 3), interp1(sv, zn, 3), interp1(sv, zo, 3));
fprintf('  %-28s %10.1f %10.1f %10.1f\n', 'depth at 10 km (m)', interp1(sv, za, 10), interp1(sv, zn, 10), interp1(sv, zo, 10));
fprintf('  %-28s %10.1f %10.1f %10.1f\n', 'axis through -15 m (km)', at(za, -15), at(zn, -15), at(zo, -15));
fprintf('  %-28s %10.1f %10.1f %10.1f\n', 'axis through -30 m (km)', at(za, -30), at(zn, -30), at(zo, -30));
nv = -30:0.05:30;
zxa = real_sn(8 + 0 * nv, nv); zxn = new(8 + 0 * nv, y0n + nv); zxo = old(8 + 0 * nv, y0o + nv);
fprintf('  %-28s %10.1f %10.1f %10.1f\n', 'crest 8 km out (m)', max(zxa(abs(nv) < 3)), max(zxn), max(zxo));
fprintf('  %-28s %10.1f %10.1f %10.1f\n', 'beside it, n = 15 km (m)', mean(real_sn([8 8], [-15 15])), new(8, y0n + 15), old(8, y0o + 15));

% ── figure ───────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [40 40 1900 1000], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl, 1, [2 1]); hold(ax, 'on');
xg = 0:0.1:R.Lx * km; yg = 0:0.1:R.Ly * km;
[X, Y] = meshgrid(xg, yg); Z = new(X, Y); Z(Z >= 0) = NaN;
hp = pcolor(ax, xg, yg, Z); set(hp, 'EdgeColor', 'none');
try, colormap(ax, flipud(cmocean('deep'))); catch, colormap(ax, parula); end
clim(ax, [-50 0]);
[C, hc] = contour(ax, xg, yg, Z, [-5 -10 -15 -20 -25 -30 -40], 'k', 'LineWidth', 0.8);
clabel(C, hc, 'FontSize', fs - 6, 'LabelSpacing', 400);
xline(ax, p.cape_length + p.break_distance, '--', 'Color', [0.8 0 0], 'LineWidth', 1.5);
xline(ax, (R.Lx - R.east_sponge_width) * km, ':', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.5);
yline(ax, [20, R.Ly * km - 20], ':', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.5);
set(ax, 'Color', [0.9 0.9 0.9]); axis(ax, 'equal'); xlim(ax, [0 R.Lx * km]); ylim(ax, [0 R.Ly * km]);
cb = colorbar(ax); cb.Label.String = 'z (m)'; cb.FontSize = fs;
lab_(ax, 'x (km)', 'y (km)', 'shoal\_ds bottom', fs);

ax = nexttile(tl, 2); hold(ax, 'on');
plot(ax, sv, za, 'k-', 'LineWidth', lw, 'DisplayName', 'GEBCO, from the cape point');
plot(ax, sv, zn, '-', 'Color', [0 0.45 0.74], 'LineWidth', lw, 'DisplayName', 'shoal\_ds');
plot(ax, sv, zo, '--', 'Color', [0.85 0.33 0.1], 'LineWidth', lw, 'DisplayName', 'shoal\_ref (old)');
fin_(ax, 's along the shoal axis (km)', [0 45], 'along the axis', fs);

ax = nexttile(tl, 3); hold(ax, 'on');
plot(ax, nv, zxa, 'k-', 'LineWidth', lw, 'DisplayName', 'GEBCO');
plot(ax, nv, zxn, '-', 'Color', [0 0.45 0.74], 'LineWidth', lw, 'DisplayName', 'shoal\_ds');
plot(ax, nv, zxo, '--', 'Color', [0.85 0.33 0.1], 'LineWidth', lw, 'DisplayName', 'shoal\_ref (old)');
fin_(ax, 'n across the axis (km)', [-30 30], 'across, 8 km out', fs);

ax = nexttile(tl, 5); hold(ax, 'on');
dv = 0:0.05:45;
[zN, dN] = coast_(@(d) Fr(25 + 0 * d, d), dv); [zW, dW] = coast_(@(d) Fr(-d, -25 + 0 * d), dv);
plot(ax, dN, zN, 'k-', 'LineWidth', lw, 'DisplayName', 'GEBCO, 25 km N of the cape');
plot(ax, dW, zW, 'k:', 'LineWidth', lw, 'DisplayName', 'GEBCO, 25 km W of the cape');
plot(ax, dv, new(dv, 140 + 0 * dv), '-', 'Color', [0 0.45 0.74], 'LineWidth', lw, 'DisplayName', 'shoal\_ds');
plot(ax, dv, old(dv, 140 + 0 * dv), '--', 'Color', [0.85 0.33 0.1], 'LineWidth', lw, 'DisplayName', 'shoal\_ref (old)');
fin_(ax, 'distance from the coast (km)', [0 45], 'the shelf away from the shoal', fs);

ax = nexttile(tl, 6); hold(ax, 'on');
for xo = [4 8 12 16]
    plot(ax, nv, new(xo + 0 * nv, y0n + nv), '-', 'LineWidth', 2, 'DisplayName', sprintf('x = %g km', xo));
end
fin_(ax, 'n across the axis (km)', [-20 20], 'shoal\_ds across, at x', fs);

if ~isfolder(o.outdir), mkdir(o.outdir); end
if ~isfolder(fullfile(o.outdir, 'pdfs')), mkdir(fullfile(o.outdir, 'pdfs')); end
png = fullfile(o.outdir, 'shoal_ds_bathymetry.png');
exportgraphics(f, png, 'Resolution', 150);
exportgraphics(f, fullfile(o.outdir, 'pdfs', 'shoal_ds_bathymetry.pdf'), 'ContentType', 'vector');
fprintf('Wrote %s and pdfs/shoal_ds_bathymetry.pdf\n', png);
end

% ═════════════════════════════════════════════════════════════════════════
function lab_(ax, xl, yl, ttl, fs)
xlabel(ax, xl, 'FontWeight', 'bold'); ylabel(ax, yl, 'FontWeight', 'bold'); title(ax, ttl, 'FontWeight', 'bold');
set(ax, 'FontSize', fs, 'Box', 'on', 'Layer', 'top');
end

function fin_(ax, xl, xlm, ttl, fs)
grid(ax, 'on'); xlim(ax, xlm); ylim(ax, [-52 2]);
lab_(ax, xl, 'z (m)', ttl, fs);
legend(ax, 'Location', 'southwest', 'FontSize', fs - 6);
end

function [z, d] = coast_(F, dv)
% a real profile from its ocean coast: the last point above -1 m before the
% profile first passes -5 m (behind it: the barrier island and the sound)
zz = F(dv(:))'; k5 = find(zz < -5, 1); k = find(zz(1:k5) > -1, 1, 'last');
d = dv(k:end) - dv(k); z = zz(k:end);
end

function Z = sample_(f, LON, LAT, kx, ky)
lon = double(ncread(f, 'lon')); lat = double(ncread(f, 'lat'));
Z0 = double(ncread(f, 'elevation'));
if size(Z0, 1) == numel(lon), Z0 = Z0'; end
i = lon >= min(LON(:)) - 0.1 & lon <= max(LON(:)) + 0.1;
j = lat >= min(LAT(:)) - 0.1 & lat <= max(LAT(:)) + 0.1;
lon = lon(i); lat = lat(j); Z0 = Z0(j, i);
Z0 = smooth_nan_(Z0, 1 / ((lon(2) - lon(1)) * kx), 1 / ((lat(2) - lat(1)) * ky));
Z = interp2(lon, lat, Z0, LON, LAT);
end

function Zs = smooth_nan_(Z, sx, sy)
kx = -ceil(3 * sx):ceil(3 * sx); ky = (-ceil(3 * sy):ceil(3 * sy))';
K = exp(-ky .^ 2 / (2 * sy ^ 2)) * exp(-kx .^ 2 / (2 * sx ^ 2));
ok = ~isnan(Z); Z0 = Z; Z0(~ok) = 0;
Zs = conv2(Z0, K, 'same') ./ conv2(double(ok), K, 'same'); Zs(~ok) = NaN;
end
