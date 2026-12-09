function front_winter_preview(varargin)
% FRONT_WINTER_PREVIEW  a stylized WINTER cross-shelf front, next to the summer one
%
%   front_winter_preview()
%
% Winter (AR-26, January 2018; B2 December-February):
%   offshore  cast 77: about 23.1 degC and 36.43 psu to 30 m, 22.6 degC at 45 m
%   inshore   Raleigh Bay section (34 47'N): 16.0 -> 23.1 degC over about 65 km,
%             S 36.1 -> 36.4, well mixed top to bottom
% so the winter front is FULL DEPTH (G = 1): T' = -dT xshape(x), S' = -dS xshape(x),
% with xshape = (1 - tanh((x - X)/W))/2 and W wide enough to spread the change
% over the shelf. Thermal wind referenced to v = 0 at the bottom:
%   v_tw = (g Gam / f) xshape'(x) (z + h)
% Summer (PT2E background + bottom-intensified 3 K front) is drawn alongside.
% Linear EOS as the model runs: alpha 1.67e-4, beta 7.8e-4.
% One section at y = 140 km (straight coast).

p = inputParser;
addParameter(p, 'dT', 7.0); addParameter(p, 'dS', 0.3);
addParameter(p, 'X', 27.0); addParameter(p, 'W', 15.0);
addParameter(p, 'ysec', 140.0);
addParameter(p, 'outdir', fullfile(fileparts(mfilename('fullpath')), '..', '..', 'unc-shoals-output'));
parse(p, varargin{:}); o = p.Results;

g = 9.81; f = 8.42e-5; alpha = 1.67e-4; beta = 7.8e-4;
xc = 0.125:0.25:65; zc = -49.5:1:-0.5;
bp = struct('Zs', 0.0, 'tip_depth', -5.25, 'crest_length', 7.5, 'shoulder_length', 1.0, ...
            'taper_length', 5.0, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
            'break_distance', 22.5, 'rise_width', 1.5, 'h_deep', -50.0, ...
            'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
zb = capeprofile_bottom(xc, o.ysec + 0 * xc, bp);
[Xz, Zz] = meshgrid(xc, zc);
h = repmat(-zb, numel(zc), 1);
wet = Zz >= repmat(max(ceil(zb - 0.5) + 0.5, zc(1)), numel(zc), 1) & h > 0.5;

% ---- winter ----
Toff = @(z) 23.1 - 0.5 * max(0, (-z - 30) / 15);       % cast 77, stylized
Soff = @(z) 36.43 + 0 * z;
xs = @(x) 0.5 * (1 - tanh((x - o.X) / o.W));
dxs = @(x) -0.5 / (o.W * 1e3) * sech((x - o.X) / o.W).^2;
Tw = Toff(Zz) - o.dT * xs(Xz);
Sw = Soff(Zz) - o.dS * xs(Xz);
Gw = beta * o.dS - alpha * o.dT;
vw = g * Gw / f * dxs(Xz) .* (Zz + h) * 100;            % cm/s

% ---- summer (PT2E + bottom-intensified 3 K, 0.3 psu, W 10 km, H 10 m) ----
Ts = pwl_(Zz, 24.5378, 24.3073, 23.4116, 8.59) - 3 * xs10_(Xz) .* (1 - exp(Zz / 10));
Ss = pwl_(Zz, 35.5830, 35.9986, 36.1776, 1.0) - 0.3 * xs10_(Xz) .* (1 - exp(Zz / 10));

rho = @(T, S) 1025 * (1 - alpha * (T - 20) + beta * (S - 35)) - 1000;   % linear EOS, sigma
Tw(~wet) = NaN; Sw(~wet) = NaN; vw(~wet) = NaN; Ts(~wet) = NaN; Ss(~wet) = NaN;
rw = rho(Tw, Sw); rs = rho(Ts, Ss);

% ---- numbers ----
[~, i8] = min(abs(xc - 8)); [~, i45] = min(abs(xc - 45));
N2 = @(r, i) g / 1025 * max(0, -(r(find(wet(:, i), 1, 'first'), i) - r(end, i)) / (zc(end) - zc(find(wet(:, i), 1, 'first'))));
[~, iX] = min(abs(xc - o.X));
M2w = g * abs(Gw) / (2 * o.W * 1e3);
N2w = max(N2(rw, i45), 1e-6);
fprintf('Winter: g'' = %.2e m/s^2, max M^2 = %.2e s^-2, N^2 offshore %.1e, inshore %.1e s^-2\n', ...
        g * abs(Gw), M2w, N2(rw, i45), N2(rw, i8));
fprintf('        Ri = N^2 f^2 / M^4 = %.2g (offshore N); Eady e-folding %.2g days; max v_tw %.1f cm/s\n', ...
        N2w * f^2 / M2w^2, 1 / (0.31 * f / sqrt(N2w * f^2 / M2w^2)) / 86400, max(abs(vw(:))));

% ---- figure ----
fig = figure('Color', 'w', 'Position', [60 40 1500 800]);
tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
cT = [14 25]; cS = [35.5 36.5];
sec_(tl, 1, xc, zc, Ts, rs, cT, cmocean('thermal'), '(°C)', 'Summer (PT2E + bottom-intensified 3 K): T, isopycnals', o.X, true);
sec_(tl, 2, xc, zc, Ss, rs, cS, cmocean('haline'), '(psu)', 'Summer: S, isopycnals', o.X, false);
ax = nexttile(tl, 3); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
prof_(ax, Ts, wet, zc, i8, i45, 'T (°C)'); title(ax, 'Summer T profiles'); xlim(ax, cT);
ax = sec_(tl, 4, xc, zc, Tw, rw, cT, cmocean('thermal'), '(°C)', ...
          sprintf('Winter (full-depth front, %g K, %g psu, W = %g km): T, isopycnals', o.dT, o.dS, o.W), o.X, true);
[cc, hc] = contour(ax, xc, zc, vw, 1:2:30, 'w', 'LineWidth', 0.8); clabel(cc, hc, 'FontSize', 8, 'Color', 'w');
text(ax, 50, -45, 'white: thermal-wind v (cm/s)', 'Color', 'w', 'FontSize', 10, 'HorizontalAlignment', 'center');
sec_(tl, 5, xc, zc, Sw, rw, cS, cmocean('haline'), '(psu)', 'Winter: S, isopycnals', o.X, false);
ax = nexttile(tl, 6); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
prof_(ax, Tw, wet, zc, i8, i45, 'T (°C)'); title(ax, 'Winter T profiles'); xlim(ax, cT);
title(tl, sprintf('Cross-shore section at y = %g km (straight coast). Black: \\sigma (linear EOS) every 0.25', o.ysec), 'FontSize', 14);
f1 = fullfile(o.outdir, 'front_winter_vs_summer.png');
exportgraphics(fig, f1, 'Resolution', 130);
fprintf('Wrote %s\n', f1);
end

function s = xs10_(x)
s = 0.5 * (1 - tanh((x - 27) / 10));
end

function ax = sec_(tl, k, xc, zc, C, r, cl, cmap, cbl, ttl, X, firstcol)
ax = nexttile(tl, k);
im = imagesc(ax, xc, zc, C); set(im, 'AlphaData', ~isnan(C));
set(ax, 'YDir', 'normal', 'Color', [0.9 0.9 0.9], 'Layer', 'top', 'FontSize', 11); box(ax, 'on'); hold(ax, 'on');
colormap(ax, cmap); clim(ax, cl); cb = colorbar(ax); cb.Title.String = cbl;
lev = floor(min(r(:)) * 4) / 4:0.25:ceil(max(r(:)) * 4) / 4;
[cc, hc] = contour(ax, xc, zc, r, lev, 'k', 'LineWidth', 0.6); clabel(cc, hc, 'FontSize', 7, 'LabelSpacing', 500);
xline(ax, X, 'k--'); ylim(ax, [-50 0]); xlabel(ax, 'x (km)');
if firstcol, ylabel(ax, 'z (m)'); else, yticklabels(ax, []); end
title(ax, ttl, 'FontSize', 11);
end

function prof_(ax, T, wet, zc, i8, i45, xl)
plot(ax, T(wet(:, i8), i8), zc(wet(:, i8)), '-', 'Color', [0.15 0.35 0.85], 'LineWidth', 2, 'DisplayName', 'x = 8 km (inshore)');
plot(ax, T(wet(:, i45), i45), zc(wet(:, i45)), '-', 'Color', [0.85 0.3 0.1], 'LineWidth', 2, 'DisplayName', 'x = 45 km (outer shelf)');
ylim(ax, [-30 0]); xlabel(ax, xl); ylabel(ax, 'z (m)'); legend(ax, 'Location', 'southwest'); set(ax, 'FontSize', 11);
end

function v = pwl_(z, v1, v2, v3, s)
z1 = -5; z2 = -15; z3 = -30; d = 2.5;
v2 = v1 + s * (v2 - v1); v3 = v1 + s * (v3 - v1);
m12 = (v2 - v1) / (z2 - z1); m23 = (v3 - v2) / (z3 - z2);
w = @(z0) 0.5 * (1 - tanh((z - z0) / d));
w1 = w(z1); w2 = w(z2); w3 = w(z3);
v = v1 .* (1 - w1) + (v1 + m12 * (z - z1)) .* (w1 - w2) + (v2 + m23 * (z - z2)) .* (w2 - w3) + v3 .* w3;
end
