function front_options_preview(varargin)
% FRONT_OPTIONS_PREVIEW  initial T and S of the proposed cross-shelf front, two shapes
%
%   front_options_preview()                       defaults below
%   front_options_preview('dT', 7, 'outdir', d)   any option by name
%
% Rebuilds the initial state of the PT2E_Zs0_L10 run from the model's own
% formulas (no model output needed) and adds a cross-shelf front:
%   background  T_south_pwl, S_south_pwl (src/flow_over_shoals_sweep.jl) with
%               strat_scale_T = 8.59, strat_scale_S = 1, deep_strat_frac = 0
%               (gradient_IC = false, so uniform in y)
%   bottom      capeprofile_bottom with the PT2E_Zs0_L10 parameters
%   front       T' = -dT xshape(x) G(z),  S' = -dS xshape(x) G(z)
%               xshape = (1 - tanh((x - X)/W))/2   (src/front_profile.jl)
%     surface-trapped     G = exp(z/H)         (the existing code)
%     bottom-intensified  G = 1 - exp(z/H)     (proposed: 0 at the surface,
%                                               -> 1 below about 2H)
%
% Figure 1, in the vishoals layout: per option, the surface T and S maps
% (top two rows) and the mid-y XZ section through the shoal axis, y = shoal_y0
% (the midy_*.nc slice). Colour limits are shared across the options.
% Figure 2: the bottom-cell T map and the thermal-wind v that balances each
% front (v = 0 at the bottom for the bottom-intensified shape; v -> 0 at depth
% as in front_tw_v for the surface-trapped one).
%
% Linear EOS (eos_choice = :linear): alpha = 1.67e-4, beta = 7.8e-4.

p = inputParser;
addParameter(p, 'dT', 3.0);          % K, inshore colder
addParameter(p, 'dS', 0.3);          % psu, inshore fresher
addParameter(p, 'X', 27.0);          % km, front position
addParameter(p, 'W', 10.0);          % km, tanh half-width
addParameter(p, 'H', 10.0);          % m, e-folding depth of G
addParameter(p, 'outdir', fullfile(fileparts(mfilename('fullpath')), '..', '..', 'unc-shoals-output'));
parse(p, varargin{:});
o = p.Results;

% ---------- grid and bottom (PT2E_Zs0_L10) ----------
dx = 0.25; Lx = 95; Ly = 160; dz = 1; Lz = 50;
xc = dx/2:dx:Lx; yc = dx/2:dx:Ly; zc = -Lz+dz/2:dz:-dz/2;
bp = struct('Zs', 0.0, 'tip_depth', -5.25, 'crest_length', 7.5, 'shoulder_length', 1.0, ...
            'taper_length', 5.0, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
            'break_distance', 22.5, 'rise_width', 1.5, 'h_deep', -50.0, ...
            'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
[Xc, Yc] = meshgrid(xc, yc);
zb = capeprofile_bottom(Xc, Yc, bp);                  % Ny x Nx
[~, j0] = min(abs(yc - bp.y0));
zb0 = zb(j0, :);
[Xz, Zz] = meshgrid(xc, zc);                          % Nz x Nx

% ---------- background ----------
sT = 8.59; sS = 1.0;
Tb = @(z) pwl_(z, 24.5378, 24.3073, 23.4116, sT);
Sb = @(z) pwl_(z, 35.5830, 35.9986, 36.1776, sS);
zbot = max(ceil(zb - 0.5) + 0.5, zc(1));              % centre of the lowest wet cell
zbot0 = max(ceil(zb0 - 0.5) + 0.5, zc(1));
wet_s = zb < -dz/2;                                    % surface cell wet
wet_z = Zz >= zbot0 & zb0 < -dz/2;

% ---------- options ----------
xs = @(x) 0.5 * (1 - tanh((x - o.X) / o.W));
dxs = @(x) -0.5 / (o.W * 1e3) * sech((x - o.X) / o.W).^2;      % per m
H = o.H;
opts = struct('name', {'No front', 'Surface-trapped', 'Bottom-intensified'}, ...
              'G', {@(z) 0 * z, @(z) exp(z / H), @(z) 1 - exp(z / H)});
alpha = 1.67e-4; beta = 7.8e-4; g = 9.81; f = 8.42e-5;
Gam = beta * o.dS - alpha * o.dT;

for k = 1:3
    G = opts(k).G;
    opts(k).Tsurf = Tb(-dz/2) - o.dT * xs(Xc) .* G(-dz/2);
    opts(k).Ssurf = Sb(-dz/2) - o.dS * xs(Xc) .* G(-dz/2);
    opts(k).Tbot  = Tb(zbot)  - o.dT * xs(Xc) .* G(zbot);
    opts(k).Txz   = Tb(Zz)    - o.dT * xs(Xz) .* G(Zz);
    opts(k).Sxz   = Sb(Zz)    - o.dS * xs(Xz) .* G(Zz);
    % thermal wind f dv/dz = db/dx, b' = g Gam xshape G
    h = -zb0;
    switch k
        case 1, I = 0 * Zz;
        case 2, I = H * exp(Zz / H);                                   % v -> 0 at depth
        case 3, I = (Zz + h) - H * (exp(Zz / H) - exp(-h / H));        % v = 0 at the bottom
    end
    opts(k).vxz = g / f * Gam * dxs(Xz) .* I;
    opts(k).Tsurf(~wet_s) = NaN; opts(k).Ssurf(~wet_s) = NaN; opts(k).Tbot(~wet_s) = NaN;
    opts(k).Txz(~wet_z) = NaN; opts(k).Sxz(~wet_z) = NaN; opts(k).vxz(~wet_z) = NaN;
end

lim = @(f) [min(cellfun(@(a) min(a(:)), {opts.(f)})), max(cellfun(@(a) max(a(:)), {opts.(f)}))];
cT = lim('Tsurf'); cS = lim('Ssurf'); cTz = lim('Txz'); cSz = lim('Sxz'); cTb = lim('Tbot');
vm = max(cellfun(@(a) max(abs(a(:))), {opts.vxz})); cV = [-vm vm];

fprintf('Front: dT %.2f K, dS %.2f psu at x = %.1f km, W = %.1f km, H = %.1f m\n', o.dT, o.dS, o.X, o.W, H);
fprintf('Gamma = beta dS - alpha dT = %.3e; g'' = g|Gamma| = %.2e m/s^2\n', Gam, g * abs(Gam));
for k = 1:3
    fprintf('  %-19s surface T %.2f-%.2f  S %.2f-%.2f | bottom T %.2f-%.2f | max|v_tw| %.3f m/s\n', ...
        opts(k).name, min(opts(k).Tsurf(:)), max(opts(k).Tsurf(:)), min(opts(k).Ssurf(:)), max(opts(k).Ssurf(:)), ...
        min(opts(k).Tbot(:)), max(opts(k).Tbot(:)), max(abs(opts(k).vxz(:))));
end

if ~exist(o.outdir, 'dir'), mkdir(o.outdir); end
tag = sprintf('dT%g_dS%g_X%g_W%g_H%g', o.dT, o.dS, o.X, o.W, H);
sup = sprintf('Front preview (PT2E\\_Zs0\\_L10 initial state): \\DeltaT = %g K, \\DeltaS = %g psu, X = %g km, W = %g km, H = %g m', ...
              o.dT, o.dS, o.X, o.W, H);

% ---------- figure 1: surface T, S and mid-y XZ (vishoals layout) ----------
fig = figure('Color', 'w', 'Position', [80 50 1350 700]);
tl = tiledlayout(fig, 3, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:3
    c = 2 * k - 1;
    ax = panel_xy_(tl, c, xc, yc, opts(k).Tsurf, cT, cmocean('thermal'), '(°C)', c == 1, bp, zb);
    title(ax, {opts(k).name, 'Temperature'}, 'FontSize', 15, 'FontWeight', 'bold');
    ax = panel_xy_(tl, c + 1, xc, yc, opts(k).Ssurf, cS, cmocean('haline'), '(psu)', false, bp, zb);
    title(ax, {opts(k).name, 'Salinity'}, 'FontSize', 15, 'FontWeight', 'bold');
    panel_xz_(tl, 12 + c, xc, zc, opts(k).Txz, cTz, cmocean('thermal'), '(°C)', c == 1, o.X);
    panel_xz_(tl, 13 + c, xc, zc, opts(k).Sxz, cSz, cmocean('haline'), '(psu)', false, o.X);
end
title(tl, sup, 'FontSize', 14);
f1 = fullfile(o.outdir, ['front_options_TS_' tag '.png']);
exportgraphics(fig, f1, 'Resolution', 150);
fprintf('Wrote %s\n', f1);

% ---------- figure 2: bottom T and thermal wind ----------
fig2 = figure('Color', 'w', 'Position', [80 50 1350 700]);
tl2 = tiledlayout(fig2, 3, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:3
    c = 2 * k - 1;
    ax = panel_xy_(tl2, c, xc, yc, opts(k).Tbot, cTb, cmocean('thermal'), '(°C)', c == 1, bp, zb);
    title(ax, {opts(k).name, 'Bottom T'}, 'FontSize', 15, 'FontWeight', 'bold');
    ax = panel_xy_(tl2, c + 1, xc, yc, opts(k).Tsurf - opts(1).Tsurf, ...
                   [-o.dT 0], cmocean('thermal'), '(°C)', false, bp, zb);
    title(ax, {opts(k).name, 'Surface T'''}, 'FontSize', 15, 'FontWeight', 'bold');
    ax = panel_xz_(tl2, 12 + c, xc, zc, opts(k).Txz - opts(1).Txz, [-o.dT 0], cmocean('thermal'), '(°C)', c == 1, o.X);
    title(ax, 'T'' (mid-y)', 'FontSize', 13);
    ax = panel_xz_(tl2, 13 + c, xc, zc, opts(k).vxz, cV, cmocean('balance'), '(m s^{-1})', false, o.X);
    title(ax, 'thermal-wind v', 'FontSize', 13);
end
title(tl2, sup, 'FontSize', 14);
f2 = fullfile(o.outdir, ['front_options_bottom_tw_' tag '.png']);
exportgraphics(fig2, f2, 'Resolution', 150);
fprintf('Wrote %s\n', f2);
end

% =====================================================================
function v = pwl_(z, v1, v2, v3, s)
% T_south_pwl / S_south_pwl: smooth piecewise linear, knots -5, -15, -30 m,
% scaled by strat_scale, constant below -30 m (deep_strat_frac = 0)
if s == 0, v = v1 + 0 * z; return; end
z1 = -5; z2 = -15; z3 = -30; d = 2.5;
v2 = v1 + s * (v2 - v1); v3 = v1 + s * (v3 - v1);
m12 = (v2 - v1) / (z2 - z1); m23 = (v3 - v2) / (z3 - z2);
w = @(z0) 0.5 * (1 - tanh((z - z0) / d));
w1 = w(z1); w2 = w(z2); w3 = w(z3);
v = v1 .* (1 - w1) + (v1 + m12 * (z - z1)) .* (w1 - w2) + (v2 + m23 * (z - z2)) .* (w2 - w3) + v3 .* w3;
end

function ax = panel_xy_(tl, idx, xc, yc, C, cl, cmap, cbl, firstcol, bp, zb)
% as vishoals panel_xy: imagesc, grey land, 2-row tile
ax = nexttile(tl, idx, [2 1]);
h = imagesc(ax, xc, yc, C); set(h, 'AlphaData', ~isnan(C));
set(ax, 'YDir', 'normal', 'Color', [0.9 0.9 0.9], 'Layer', 'top', 'LineWidth', 0.8, 'FontSize', 12);
box(ax, 'on'); hold(ax, 'on');
contour(ax, xc, yc, zb, [-10 -20 -30 -40], 'Color', [0.3 0.3 0.3], 'LineWidth', 0.4);
yline(ax, bp.y0, 'k:', 'LineWidth', 1);
colormap(ax, cmap); clim(ax, cl);
cb = colorbar(ax); cb.FontSize = 11; cb.Title.String = cbl;
xlim(ax, [0 90]); ylim(ax, [yc(1) yc(end)]);
xlabel(ax, 'x (km)', 'FontSize', 13);
if firstcol, ylabel(ax, 'y (km)', 'FontSize', 14, 'FontWeight', 'bold'); else, yticklabels(ax, []); end
end

function ax = panel_xz_(tl, idx, xc, zc, C, cl, cmap, cbl, firstcol, X)
% as vishoals panel_xz: unsmoothed, grey bottom
ax = nexttile(tl, idx, [1 1]);
h = imagesc(ax, xc, zc, C); set(h, 'AlphaData', ~isnan(C));
set(ax, 'YDir', 'normal', 'Color', [0.9 0.9 0.9], 'Layer', 'top', 'LineWidth', 0.8, 'FontSize', 12);
box(ax, 'on'); hold(ax, 'on');
xline(ax, X, 'k--', 'LineWidth', 0.8);
colormap(ax, cmap); clim(ax, cl);
cb = colorbar(ax); cb.FontSize = 11; cb.Title.String = cbl;
xlim(ax, [0 90]); ylim(ax, [zc(1) - 0.5, 0]);
xlabel(ax, 'x (km)', 'FontSize', 13);
if firstcol, ylabel(ax, 'z (m)', 'FontSize', 14, 'FontWeight', 'bold'); else, yticklabels(ax, []); end
end
