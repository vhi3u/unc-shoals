function front_north_inner_preview(varargin)
% FRONT_NORTH_INNER_PREVIEW  cross-shelf front with the NORTH (B1, Mid-Atlantic
% Bight) water inshore and the PT2E south water offshore
%
%   front_north_inner_preview()               W = 10 km, X = 27 km
%   front_north_inner_preview('sTn', 8.59)    scale the north T profile too (breaks it)
%
%   T(x,z) = T_out(z) + (T_in(z) - T_out(z)) xshape(x),  same for S
%   inner  T_north_pwl, S_north_pwl (strat_scale 'sTn', 'sSn'; default 1)
%   outer  T_south_pwl (strat_scale_T 8.59), S_south_pwl (1): the PT2E water
%   xshape = (1 - tanh((x - X)/W))/2
% Thermal wind from the computed buoyancy, v = 0 at the local bottom:
%   v(z) = (1/f) int_{-h}^{z} db/dx dz'
% Linear EOS as the model runs (alpha 1.67e-4, beta 7.8e-4). Section at
% y = 140 km (straight coast).

p = inputParser;
addParameter(p, 'X', 27.0); addParameter(p, 'W', 10.0);
addParameter(p, 'sTn', 1.0); addParameter(p, 'sSn', 1.0);
addParameter(p, 'ysec', 140.0);
addParameter(p, 'outdir', fullfile(fileparts(mfilename('fullpath')), '..', '..', 'unc-shoals-output'));
parse(p, varargin{:}); o = p.Results;

g = 9.81; f = 8.42e-5; alpha = 1.67e-4; beta = 7.8e-4;
dx = 0.25; xc = dx/2:dx:65; zc = -49.5:1:-0.5;
bp = struct('Zs', 0.0, 'tip_depth', -5.25, 'crest_length', 7.5, 'shoulder_length', 1.0, ...
            'taper_length', 5.0, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
            'break_distance', 22.5, 'rise_width', 1.5, 'h_deep', -50.0, ...
            'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
zb = capeprofile_bottom(xc, o.ysec + 0 * xc, bp);
[Xz, Zz] = meshgrid(xc, zc);
wet = Zz >= repmat(max(ceil(zb - 0.5) + 0.5, zc(1)), numel(zc), 1) & repmat(zb < -0.5, numel(zc), 1);

Tin = pwl_(Zz, 20.5389, 17.8875, 14.3323, o.sTn, -35);
Sin = pwl_(Zz, 32.6264, 33.7062, 33.2648, o.sSn, -35);
Tout = pwl_(Zz, 24.5378, 24.3073, 23.4116, 8.59, -30);
Sout = pwl_(Zz, 35.5830, 35.9986, 36.1776, 1.0, -30);
xs = 0.5 * (1 - tanh((Xz - o.X) / o.W));
T = Tout + (Tin - Tout) .* xs;
S = Sout + (Sin - Sout) .* xs;
b = g * (alpha * (T - 20) - beta * (S - 35));
bx = [diff(b(:, 1:2), 1, 2), (b(:, 3:end) - b(:, 1:end-2)) / 2, diff(b(:, end-1:end), 1, 2)] / (dx * 1e3);
bx(~wet) = 0;
v = cumsum(bx, 1) / f;                    % from the bottom up, dz = 1 m: v = 0 below the bottom
sig = 1025 * (1 - alpha * (T - 20) + beta * (S - 35)) - 1000;
T(~wet) = NaN; S(~wet) = NaN; v(~wet) = NaN; sig(~wet) = NaN;

% numbers at the front
[~, iX] = min(abs(xc - o.X)); w = wet(:, iX);
M2 = max(abs(bx(:)));
bcol = b(w, iX); zcol = zc(w);
N2 = (bcol(end) - bcol(1)) / (zcol(end) - zcol(1));
gp_s = b(end, end) - b(end, 1); gp_b = b(find(wet(:, iX), 1), end) - b(find(wet(:, iX), 1), 1);
Ri = N2 * f^2 / M2^2;
fprintf('Inner = north (sTn %g, sSn %g), outer = PT2E south; X %g km, W %g km\n', o.sTn, o.sSn, o.X, o.W);
fprintf('  surface T %.2f -> %.2f, S %.2f -> %.2f; g'' surface %.2e, near bottom (z = %.0f) %.2e m/s^2\n', ...
        T(end, 1), T(end, end), S(end, 1), S(end, end), gp_s, zc(find(wet(:, iX), 1)), gp_b);
fprintf('  max M^2 %.2e s^-2, column-mean N^2 at the front %.2e s^-2, Ri %.2g, Eady e-folding %.2g d\n', ...
        M2, N2, Ri, 1 / (0.31 * f / sqrt(Ri)) / 86400);
fprintf('  thermal wind: max %+.3f, min %+.3f m/s (negative = southward, against v0 = +0.075)\n', max(v(:)), min(v(:)));

fig = figure('Color', 'w', 'Position', [60 60 1700 480]);
tl = tiledlayout(fig, 1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
sec_(tl, 1, xc, zc, T, sig, [min(T(:)) max(T(:))], cmocean('thermal'), '(°C)', 'T, \sigma', o.X, true);
sec_(tl, 2, xc, zc, S, sig, [min(S(:)) max(S(:))], cmocean('haline'), '(psu)', 'S, \sigma', o.X, false);
vm = max(abs(v(:)));
ax = sec_(tl, 3, xc, zc, v, sig, [-vm vm], cmocean('balance'), '(m s^{-1})', 'thermal-wind v, \sigma', o.X, false);
ax = nexttile(tl, 4); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
i8 = find(xc >= 8, 1); i45 = find(xc >= 45, 1);
yyaxis(ax, 'left');
plot(ax, T(wet(:, i8), i8), zc(wet(:, i8)), '-', 'Color', [0.15 0.35 0.85], 'LineWidth', 2);
plot(ax, T(wet(:, i45), i45), zc(wet(:, i45)), '-', 'Color', [0.85 0.3 0.1], 'LineWidth', 2);
ylim(ax, [-30 0]); ylabel(ax, 'z (m)'); xlabel(ax, 'T (°C)');
ax.YAxis(1).Color = 'k'; ax.YAxis(2).Visible = 'off';
legend(ax, {'x = 8 km (north water)', 'x = 45 km (south water)'}, 'Location', 'southwest');
title(ax, 'T profiles', 'FontSize', 12);
title(tl, sprintf(['Inner = T/S\\_north (B1), outer = PT2E T/S\\_south; front at x = %g km, W = %g km, ' ...
    'section y = %g km. Ri \\approx %.2g, thermal wind %.2f to %+.2f m/s'], o.X, o.W, o.ysec, Ri, min(v(:)), max(v(:))), 'FontSize', 13);
f1 = fullfile(o.outdir, sprintf('front_north_inner_W%g.png', o.W));
exportgraphics(fig, f1, 'Resolution', 130);
fprintf('Wrote %s\n', f1);
end

function ax = sec_(tl, k, xc, zc, C, sig, cl, cmap, cbl, ttl, X, firstcol)
ax = nexttile(tl, k);
im = imagesc(ax, xc, zc, C); set(im, 'AlphaData', ~isnan(C));
set(ax, 'YDir', 'normal', 'Color', [0.9 0.9 0.9], 'Layer', 'top', 'FontSize', 11); box(ax, 'on'); hold(ax, 'on');
colormap(ax, cmap); clim(ax, cl); cb = colorbar(ax); cb.Title.String = cbl;
lev = floor(min(sig(:)) * 2) / 2:0.5:ceil(max(sig(:)) * 2) / 2;
[cc, hc] = contour(ax, xc, zc, sig, lev, 'k', 'LineWidth', 0.6); clabel(cc, hc, 'FontSize', 7, 'LabelSpacing', 500);
xline(ax, X, 'k--'); ylim(ax, [-50 0]); xlabel(ax, 'x (km)');
if firstcol, ylabel(ax, 'z (m)'); else, yticklabels(ax, []); end
title(ax, ttl, 'FontSize', 12);
end

function v = pwl_(z, v1, v2, v3, s, z3)
% T_*_pwl / S_*_pwl: knots -5, -15, z3 (-35 north, -30 south), deep_strat_frac 0
z1 = -5; z2 = -15; d = 2.5;
v2 = v1 + s * (v2 - v1); v3 = v1 + s * (v3 - v1);
m12 = (v2 - v1) / (z2 - z1); m23 = (v3 - v2) / (z3 - z2);
w = @(z0) 0.5 * (1 - tanh((z - z0) / d));
w1 = w(z1); w2 = w(z2); w3 = w(z3);
v = v1 .* (1 - w1) + (v1 + m12 * (z - z1)) .* (w1 - w2) + (v2 + m23 * (z - z2)) .* (w2 - w3) + v3 .* w3;
end
