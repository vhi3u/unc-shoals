function front_shape_explainer(varargin)
% FRONT_SHAPE_EXPLAINER  what "surface-trapped" vs "bottom-intensified" front means
%
%   front_shape_explainer()             dT = 7 K, section at y = 140 km
%   front_shape_explainer('dT', 3)
%
% One cross-shore section where the coast is straight (y = 140 km, away from
% the cape), PT2E_Zs0_L10 background (T_south_pwl, strat_scale_T = 8.59).
% Inshore water is made colder by dT x xshape(x) x G(z):
%   surface-trapped     G = exp(z/H)       cold anomaly at the top, gone at depth
%   bottom-intensified  G = 1 - exp(z/H)   no anomaly at the top, full at depth
% Columns: no front | surface-trapped | bottom-intensified.
%   row 1  T with isotherms every 1 degC: where they tilt is where the front is
%   row 2  the anomaly T' with the thermal-wind v that balances it (cm/s)
%   row 3  T(z) inshore (x = 8 km) and mid/outer shelf (x = 45 km)

p = inputParser;
addParameter(p, 'dT', 7.0);
addParameter(p, 'X', 27.0);     % km
addParameter(p, 'W', 10.0);     % km
addParameter(p, 'H', 10.0);     % m
addParameter(p, 'ysec', 140.0); % km
addParameter(p, 'outdir', fullfile(fileparts(mfilename('fullpath')), '..', '..', 'unc-shoals-output'));
parse(p, varargin{:}); o = p.Results;

dx = 0.25; xc = dx/2:dx:65; zc = -49.5:1:-0.5;
bp = struct('Zs', 0.0, 'tip_depth', -5.25, 'crest_length', 7.5, 'shoulder_length', 1.0, ...
            'taper_length', 5.0, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
            'break_distance', 22.5, 'rise_width', 1.5, 'h_deep', -50.0, ...
            'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
zb = capeprofile_bottom(xc, o.ysec + 0 * xc, bp);
[Xz, Zz] = meshgrid(xc, zc);
wet = Zz >= max(ceil(zb - 0.5) + 0.5, zc(1)) & zb < -0.5;

Tb = @(z) pwl_(z, 24.5378, 24.3073, 23.4116, 8.59);
xs = @(x) 0.5 * (1 - tanh((x - o.X) / o.W));
dxs = @(x) -0.5 / (o.W * 1e3) * sech((x - o.X) / o.W).^2;
H = o.H; h = -zb;
names = {'No front', 'Surface-trapped  G = e^{z/H}', 'Bottom-intensified  G = 1 - e^{z/H}'};
Gs = {@(z) 0 * z, @(z) exp(z / H), @(z) 1 - exp(z / H)};
alpha = 1.67e-4; g = 9.81; f = 8.42e-5; Gam = -alpha * o.dT;   % temperature only here

fig = figure('Color', 'w', 'Position', [60 40 1400 900]);
tl = tiledlayout(fig, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
T0 = Tb(Zz); cT = [min(T0(:)) - o.dT, max(T0(:))];
xi = [8 45]; cols = [0.15 0.35 0.85; 0.85 0.3 0.1];
for k = 1:3
    Tp = -o.dT * xs(Xz) .* Gs{k}(Zz);
    T = T0 + Tp;
    switch k
        case 1, I = 0 * Zz;
        case 2, I = H * exp(Zz / H);
        case 3, I = (Zz + h) - H * (exp(Zz / H) - exp(-h / H));
    end
    v = g / f * Gam * dxs(Xz) .* I * 100;   % cm/s
    T(~wet) = NaN; Tp(~wet) = NaN; v(~wet) = NaN;

    ax = nexttile(tl, k);
    im = imagesc(ax, xc, zc, T); set(im, 'AlphaData', ~isnan(T));
    sec_axes_(ax, cT, cmocean('thermal'), '(°C)', k == 1, o.X); hold(ax, 'on');
    [cc, hc] = contour(ax, xc, zc, T, floor(cT(1)):1:ceil(cT(2)), 'k', 'LineWidth', 0.6);
    clabel(cc, hc, 'FontSize', 8, 'LabelSpacing', 400);
    title(ax, {names{k}, 'T and isotherms'}, 'FontSize', 14);

    ax = nexttile(tl, 3 + k);
    im = imagesc(ax, xc, zc, Tp); set(im, 'AlphaData', ~isnan(Tp));
    sec_axes_(ax, [-o.dT 0], cmocean('-tempo'), '(°C)', k == 1, o.X); hold(ax, 'on');
    if k > 1
        [cc, hc] = contour(ax, xc, zc, v, 0.5:0.5:10, 'k', 'LineWidth', 0.7);
        clabel(cc, hc, 'FontSize', 8);
        title(ax, sprintf('T''  (lines: thermal-wind v, cm/s; max %.1f)', max(v(:))), 'FontSize', 12);
    else
        title(ax, 'T'' = 0', 'FontSize', 12);
    end

    ax = nexttile(tl, 6 + k); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
    for m = 1:2
        [~, i] = min(abs(xc - xi(m)));
        w = wet(:, i);
        plot(ax, T0(w, i), zc(w), ':', 'Color', cols(m, :), 'LineWidth', 1.2, 'HandleVisibility', 'off');
        Tm = T0(:, i) - o.dT * xs(xc(i)) * Gs{k}(zc(:));
        plot(ax, Tm(w), zc(w), '-', 'Color', cols(m, :), 'LineWidth', 2, ...
             'DisplayName', sprintf('x = %g km (h = %.0f m)', xi(m), -zb(i)));
    end
    xlim(ax, cT); ylim(ax, [-30 0]); set(ax, 'FontSize', 12);
    xlabel(ax, 'T (°C)'); if k == 1, ylabel(ax, 'z (m)'); end
    legend(ax, 'Location', 'southeast', 'FontSize', 10);
    title(ax, 'profiles (dotted: no front)', 'FontSize', 12);
end
title(tl, sprintf(['Cross-shore section at y = %g km (straight coast). Inshore colder by %g K, front at x = %g km ' ...
    '(dashed), W = %g km, H = %g m'], o.ysec, o.dT, o.X, o.W, H), 'FontSize', 14);
f1 = fullfile(o.outdir, sprintf('front_shape_explainer_dT%g.png', o.dT));
exportgraphics(fig, f1, 'Resolution', 130);
fprintf('Wrote %s\n', f1);
end

function sec_axes_(ax, cl, cmap, cbl, firstcol, X)
set(ax, 'YDir', 'normal', 'Color', [0.9 0.9 0.9], 'Layer', 'top', 'FontSize', 12);
box(ax, 'on'); colormap(ax, cmap); clim(ax, cl);
cb = colorbar(ax); cb.Title.String = cbl;
xline(ax, X, 'k--', 'LineWidth', 1);
ylim(ax, [-50 0]); xlabel(ax, 'x (km)');
if firstcol, ylabel(ax, 'z (m)'); else, yticklabels(ax, []); end
end

function v = pwl_(z, v1, v2, v3, s)
z1 = -5; z2 = -15; z3 = -30; d = 2.5;
v2 = v1 + s * (v2 - v1); v3 = v1 + s * (v3 - v1);
m12 = (v2 - v1) / (z2 - z1); m23 = (v3 - v2) / (z3 - z2);
w = @(z0) 0.5 * (1 - tanh((z - z0) / d));
w1 = w(z1); w2 = w(z2); w3 = w(z3);
v = v1 .* (1 - w1) + (v1 + m12 * (z - z1)) .* (w1 - w2) + (v2 + m23 * (z - z2)) .* (w2 - w3) + v3 .* w3;
end
