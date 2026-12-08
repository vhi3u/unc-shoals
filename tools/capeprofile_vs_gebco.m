function T = capeprofile_vs_gebco(varargin)
% CAPEPROFILE_VS_GEBCO  the capeprofile sweep's values against real Diamond Shoals
%
%   T = capeprofile_vs_gebco()
%   T = capeprofile_vs_gebco('outdir', '../unc-shoals-output')
%
% Reads GEBCO 2026 (filled south of 35 N from GEBCO 2024), smoothed 1 km, as
% hatteras_ideal_3d does, and draws the real bottom (black) against the
% model's capeprofile bottom (capeprofile_bottom.m) for each swept value,
% the others held at the GEBCO fit:
%   1  along the shoal axis, from the cape point: the shoal depth Zs
%   2  along the shoal axis: the shoal length Ls (break fixed at 21.7 km
%      off the point, as the real one)
%   3  across the shoal 8 km off the point: Zs, with sigma 4.4 km
%   4  away from a straight coast: the shelf, held at the GEBCO fit
%      (Zsh -26.3 m), and the Zsh values for reference (real: off the north
%      and west coasts, 25 km from the cape)
% The W-coast profile crosses the GEBCO 2026 / 2024 seam (35 N), a ~2 m step.
% Measures the real values the knobs stand for (table T) and marks them.
% Real axis: s from the cape point at 132.5 deg (Diamond Shoals' axis).
% Writes <outdir>/capeprofile_vs_gebco.png and opens the figure.

here = fileparts(mfilename('fullpath'));
ip = inputParser;
addParameter(ip, 'Zs', [0 -5 -10 -15]);
addParameter(ip, 'Ls', [10 15 20]);
addParameter(ip, 'Ls0', 15);                       % crest length held in the other rows, km
addParameter(ip, 'Zsh', [-20 -25 -30]);           % drawn for reference only
addParameter(ip, 'sigma', 4.4);
addParameter(ip, 'file', fullfile(here, '..', 'GEBCO_27_Nov_2026_00de4bdb7f16', 'gebco_2026_n36.0095_s35.007_w-76.0_e-75.0.nc'));
addParameter(ip, 'file_south', '/Users/victornguyen/Documents/MATLAB/nc-bathy/nc-bathy/GEBCO_26_Jun_2025_4b48b3ff1762/gebco_2024_n36.5345_s33.9037_w-76.6066_e-73.5451.nc');
addParameter(ip, 'cape', [-75.525078, 35.221512]);
addParameter(ip, 'axis_az', 132.5);
out0 = fullfile(here, '..', '..', 'unc-shoals-output'); if ~isfolder(out0), out0 = fullfile(here, '..', 'plots'); end
addParameter(ip, 'outdir', out0);
parse(ip, varargin{:});
o = ip.Results;

% ── real bottom, km east/north of the cape point ─────────────────────────
lon0 = o.cape(1); lat0 = o.cape(2);
kx = 6371 * cosd(lat0) * pi / 180; ky = 6371 * pi / 180;
xe = -40:0.25:45; yn = -45:0.25:35;
[XE, YN] = meshgrid(xe, yn);
Zr = sample_(o.file, lon0 + XE / kx, lat0 + YN / ky, kx, ky);
if isfile(o.file_south)
    Z2 = sample_(o.file_south, lon0 + XE / kx, lat0 + YN / ky, kx, ky);
    Zr(isnan(Zr)) = Z2(isnan(Zr));
end
Zr(Zr > 0) = 0;                                    % land at z = 0, as the model
Fr = griddedInterpolant({yn, xe}, Zr);
es = [sind(o.axis_az) cosd(o.axis_az)]; en = [sind(o.axis_az - 90) cosd(o.axis_az - 90)];
real_sn = @(s, n) reshape(Fr(s(:) * es(2) + n(:) * en(2), s(:) * es(1) + n(:) * en(1)), size(s));

% ── model ────────────────────────────────────────────────────────────────
p0 = capeprofile_bottom(); p0.sigma = o.sigma; p0.crest_length = o.Ls0;
gap = p0.break_distance - p0.crest_length;
mod_sn = @(p, s, n) capeprofile_bottom(p.cape_length + s, p.y0 + n, p);

% ── real values ──────────────────────────────────────────────────────────
sv = -5:0.1:45; za = real_sn(sv, 0 * sv);
zs2 = interp1(sv, za, 2); zs3 = interp1(sv, za, 3);
s15 = sv(find(sv > 3 & za < -15, 1));                   % the crest's end, where it plunges
s_brk = sv(find(sv > 3 & za < -30, 1));                 % the break: the axis through -30 m
zend = interp1(sv, za, s_brk - gap);
dv = 0:0.1:40;
[zN, dN] = coast_(@(d) Fr(25 + 0 * d, d), dv);           % 25 km north, going east
[zW, dW] = coast_(@(d) Fr(-d, -25 + 0 * d), dv);         % 25 km west, going south
zN_ = interp1(dN, zN, [10 20 30]); zW_ = interp1(dW, zW, [10 20 30]);
nv = -30:0.1:30; zx = real_sn(8 + 0 * nv, nv);

zm = capeprofile_bottom(p0.cape_length + sv, p0.y0 + 0 * sv, p0);
s_brk_m = sv(find(sv > 3 & zm < -30, 1));
rows = {'Zs (shoal depth), m', sprintf('%.1f (s = 2 km), %.1f (s = 3 km)', zs2, zs3), num2str(o.Zs), sprintf('%g', p0.Zs); ...
        'Ls (shoal length), km', sprintf('%.1f (axis through -15 m)', s15), num2str(o.Ls), sprintf('%g', p0.crest_length); ...
        'break (axis through -30 m), km', sprintf('%.1f', s_brk), 'fixed', sprintf('%.1f (model)', s_brk_m); ...
        'crest at its end, m', sprintf('%.1f (%.1f km before the drop)', zend, gap), '-14.8 fixed', sprintf('%g', p0.tip_depth); ...
        'shelf at 10 / 20 / 30 km off, m', sprintf('N coast %.1f / %.1f / %.1f, W coast %.1f / %.1f / %.1f', zN_, zW_), 'fixed', ...
        sprintf('%.1f / %.1f / %.1f (model)', capeprofile_bottom([10 20 30], [140 140 140], p0))};
T = cell2table(rows, 'VariableNames', {'knob', 'real_GEBCO', 'sweep', 'GEBCO_fit'});
disp(T);

% ── figure ───────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [40 40 1600 900], 'Name', 'capeprofile sweep vs GEBCO');
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
sm = -5:0.1:45;

ax = nexttile(tl); hold(ax, 'on'); real_(ax, sv, za);
cols = lines(numel(o.Zs));
for c = 1:numel(o.Zs)
    p = p0; p.Zs = o.Zs(c);
    plot(ax, sm, mod_sn(p, sm, 0 * sm), '-', 'Color', cols(c, :), 'LineWidth', 1.5, 'DisplayName', sprintf('Zs = %g m', o.Zs(c)));
end
yline(ax, zs3, 'k:', sprintf('real at s = 3 km: %.1f m', zs3), 'HandleVisibility', 'off', 'LabelHorizontalAlignment', 'right');
fin_(ax, 's along the axis from the cape point (km)', [-5 45], [-52 2], ...
     sprintf('shoal depth Zs: along the axis (Ls %g km, Zsh %g m)', p0.crest_length, p0.Zsh));

ax = nexttile(tl); hold(ax, 'on'); real_(ax, sv, za);
cols = lines(numel(o.Ls));
for c = 1:numel(o.Ls)
    p = p0; p.crest_length = o.Ls(c);
    plot(ax, sm, mod_sn(p, sm, 0 * sm), '-', 'Color', cols(c, :), 'LineWidth', 1.5, 'DisplayName', sprintf('Ls = %g km', o.Ls(c)));
end
xline(ax, s15, 'k:', sprintf('real crest end %.1f km', s15), 'HandleVisibility', 'off');
xline(ax, s_brk, 'k:', sprintf('real break %.1f km', s_brk), 'HandleVisibility', 'off');
fin_(ax, 's along the axis from the cape point (km)', [-5 45], [-52 2], ...
     sprintf('shoal length Ls: along the axis (Zs %g m, Zsh %g m)', p0.Zs, p0.Zsh));

ax = nexttile(tl); hold(ax, 'on'); real_(ax, nv, zx);
cols = lines(numel(o.Zs));
for c = 1:numel(o.Zs)
    p = p0; p.Zs = o.Zs(c);
    plot(ax, nv, mod_sn(p, 8 + 0 * nv, nv), '-', 'Color', cols(c, :), 'LineWidth', 1.5, 'DisplayName', sprintf('Zs = %g m', o.Zs(c)));
end
fin_(ax, 'n across the axis (km, + toward the north coast)', [-30 30], [-40 2], ...
     sprintf('across the shoal, 8 km off the point (\\sigma = %g km)', p0.sigma));

ax = nexttile(tl); hold(ax, 'on');
plot(ax, dN, zN, 'k-', 'LineWidth', 2.5, 'DisplayName', 'GEBCO, 25 km N of the cape, going east');
plot(ax, dW, zW, 'k--', 'LineWidth', 2, 'DisplayName', 'GEBCO, 25 km W of the cape, going south');
plot(ax, dv, capeprofile_bottom(dv, 140 + 0 * dv, p0), 'r-', 'LineWidth', 2.5, ...
     'DisplayName', sprintf('model shelf, Zsh = %g m (held, the GEBCO fit)', p0.Zsh));
for v = o.Zsh(o.Zsh ~= p0.Zsh)
    p = p0; p.Zsh = v;
    plot(ax, dv, capeprofile_bottom(dv, 140 + 0 * dv, p), ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1, ...
         'DisplayName', sprintf('Zsh = %g m', v));
end
fin_(ax, 'distance from the coast (km)', [0 40], [-52 2], 'the shelf away from the cape (held at the GEBCO fit)');

title(tl, sprintf(['capeprofile sweep values (colours) against real Diamond Shoals (black: GEBCO, smoothed 1 km); ' ...
                   'the shelf and cape held at the GEBCO fit, \\sigma %g km, tip %g m'], p0.sigma, p0.tip_depth), 'FontWeight', 'bold');
if ~isfolder(o.outdir), mkdir(o.outdir); end
png = fullfile(o.outdir, 'capeprofile_vs_gebco.png');
exportgraphics(f, png, 'Resolution', 110);
fprintf('Wrote %s\n', png);
end

function real_(ax, x, z)
plot(ax, x, z, 'k-', 'LineWidth', 2.5, 'DisplayName', 'GEBCO (real)');
end

function fin_(ax, xl, xlm, ylm, ttl)
grid(ax, 'on'); box(ax, 'on'); xlim(ax, xlm); ylim(ax, ylm);
xlabel(ax, xl); ylabel(ax, 'z (m)'); title(ax, ttl); legend(ax, 'Location', 'southwest', 'FontSize', 8);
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
