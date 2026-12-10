function R = front_forcing_numbers(varargin)
% FRONT_FORCING_NUMBERS  the numbers behind the cross-shelf front primer
%
%   R = front_forcing_numbers()
%
% For each candidate front, on the straight-coast section (y = 140 km) of the
% PT2E_Zs0_L10 bathymetry with the PT2E inflow jet v_jet(x):
%   g'      surface buoyancy contrast, inner minus outer water
%   M2      g'/(2W), peak lateral buoyancy gradient
%   U_tw    g' h_X/(2 f W), thermal-wind speed scale (h_X = depth at the front)
%   L_rho   sqrt(g' h_X)/f, frontal deformation radius
%   Ri      N^2 f^2/M2^2 with N^2 the outer-shelf column-mean stratification
%   Q_in    int int v_jet xshape dx dz, transport of inner water (m^3/s)
%   B       int int v_jet b' dx dz, lateral buoyancy flux (m^4/s^3)
%   Q_fw    int int v_jet (S_out - S)/S_out dx dz, freshwater flux (m^3/s)
%   h_b     sqrt(2 Q_in f/g'), Yankovsky & Chapman (1997) bottom-advected depth
% Case 'fix1' keeps T_north inshore and scales the salinity contrast so that
% U_tw/v0 = 0.5 at W = 20 km. Also draws the U_tw/v0 regime diagram.

p = inputParser;
addParameter(p, 'ysec', 140.0);
addParameter(p, 'outdir', fullfile(fileparts(mfilename('fullpath')), '..', '..', 'unc-shoals-output'));
parse(p, varargin{:}); o = p.Results;

g = 9.81; f = 8.42e-5; alpha = 1.67e-4; beta = 7.8e-4; v0 = 0.075; X = 27;
dx = 0.25; xc = dx/2:dx:95; zc = -49.5:1:-0.5;
bp = struct('Zs', 0.0, 'tip_depth', -5.25, 'crest_length', 7.5, 'shoulder_length', 1.0, ...
            'taper_length', 5.0, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
            'break_distance', 22.5, 'rise_width', 1.5, 'h_deep', -50.0, ...
            'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
zb = capeprofile_bottom(xc, o.ysec + 0 * xc, bp);
[Xz, Zz] = meshgrid(xc, zc);
wet = Zz >= repmat(max(ceil(zb - 0.5) + 0.5, zc(1)), numel(zc), 1) & repmat(zb < -0.5, numel(zc), 1);
hX = -interp1(xc, zb, X);
xjet = (bp.cape_length + bp.break_distance);
vjet = v0 * min(max(1 ./ (1 + exp(-80/150 * (Xz - 3))) - 1 + 1 ./ (1 + exp(40/150 * (Xz - xjet))), 0), 1);
vjet(~wet) = 0;
dA = dx * 1e3 * 1;

Tout = pwl_(Zz, 24.5378, 24.3073, 23.4116, 8.59, -30);
Sout = pwl_(Zz, 35.5830, 35.9986, 36.1776, 1.0, -30);
Tn = pwl_(Zz, 20.5389, 17.8875, 14.3323, 1.0, -35);
Sn = pwl_(Zz, 32.6264, 33.7062, 33.2648, 1.0, -35);
bf = @(T, S) g * (alpha * (T - 20) - beta * (S - 35));
bout = bf(Tout, Sout);
iO = find(xc >= 45, 1); wO = wet(:, iO);
N2out = (bout(find(wO, 1, 'last'), iO) - bout(find(wO, 1), iO)) / (zc(find(wO, 1, 'last')) - zc(find(wO, 1)));

% target salinity scaling for fix 1: U_tw/v0 = 0.5 at W = 20
gp_t = 2 * f * 20e3 * v0 * 0.5 / hX;
dT0 = Tout(end, 1) - Tn(end, 1);
dS_t = (gp_t / g + alpha * dT0) / beta;
r = dS_t / (Sout(end, 1) - Sn(end, 1));

C = struct('name', {}, 'W', {}, 'Tin', {}, 'Sin', {}, 'G', {});
H = 10;
C(end+1) = struct('name', 'south, bottom 3 K / 0.3 psu', 'W', 10, 'Tin', Tout - 3 * (1 - exp(Zz / H)), 'Sin', Sout - 0.3 * (1 - exp(Zz / H)), 'G', 'bottom');
C(end+1) = struct('name', 'south, surface 3 K / 0.3 psu', 'W', 10, 'Tin', Tout - 3 * exp(Zz / H), 'Sin', Sout - 0.3 * exp(Zz / H), 'G', 'surface');
C(end+1) = struct('name', 'winter, full depth 7 K / 0.3 psu', 'W', 15, 'Tin', [], 'Sin', [], 'G', 'winter');
C(end+1) = struct('name', 'north inner, W 10', 'W', 10, 'Tin', Tn, 'Sin', Sn, 'G', 'north');
C(end+1) = struct('name', 'north inner, W 20', 'W', 20, 'Tin', Tn, 'Sin', Sn, 'G', 'north');
C(end+1) = struct('name', sprintf('fix 1: T_north, %.2f x dS, W 20', r), 'W', 20, 'Tin', Tn, 'Sin', Sout - r * (Sout - Sn), 'G', 'north');

fprintf('h at the front (x = %g km, y = %g km) = %.1f m; outer N^2 = %.2e s^-2\n', X, o.ysec, hX, N2out);
fprintf('fix 1: target g'' = %.2e, surface dS = %.2f psu (r = %.3f), dT = %.2f K\n', gp_t, dS_t, r, dT0);
fprintf('%-38s %9s %9s %7s %7s %7s %8s %8s %8s %7s %7s\n', 'case', 'g''', 'M2', 'Utw/v0', 'Lrho', 'Ri', 'Q_in', 'B', 'Q_fw', 'h_b', 'Ld/W');
R = struct([]);
for k = 1:numel(C)
    c = C(k); W = c.W;
    xs = 0.5 * (1 - tanh((Xz - X) / W));
    if strcmp(c.G, 'winter')
        To = 23.1 - 0.5 * max(0, (-Zz - 30) / 15); So = 36.43 + 0 * Zz;
        T = To - 7 * xs; S = So - 0.3 * xs; bo = bf(To, So);
        N2 = 0;
    else
        T = Tout + (c.Tin - Tout) .* xs; S = Sout + (c.Sin - Sout) .* xs; bo = bout; So = Sout;
        N2 = N2out;
    end
    bp_ = bf(T, S) - bo; bp_(~wet) = 0;
    % surface contrast for surface/north/winter, near-bottom contrast for bottom
    if strcmp(c.G, 'bottom')
        iX = find(xc >= X, 1); kb = find(wet(:, iX), 1);
        gp = abs(bf(Tout(kb, 1) - 3 * (1 - exp(zc(kb) / H)), Sout(kb, 1) - 0.3 * (1 - exp(zc(kb) / H))) - bf(Tout(kb, 1), Sout(kb, 1)));
    else
        gp = abs(bp_(end, 1) ./ xs(end, 1));
    end
    M2 = gp / (2 * W * 1e3);
    Utw = gp * hX / (2 * f * W * 1e3);
    Lr = sqrt(gp * hX) / f / 1e3;
    Ri = N2 * f^2 / M2^2;
    Qin = sum(vjet(:) .* xs(:) .* wet(:)) * dA;
    B = sum(vjet(:) .* bp_(:)) * dA;
    fw = (So - S) ./ So; fw(~wet) = 0;
    Qfw = sum(vjet(:) .* fw(:)) * dA;
    hb = sqrt(2 * Qin * f / gp);
    fprintf('%-38s %9.2e %9.2e %7.2f %7.1f %7.2g %8.2g %8.2g %8.3g %7.1f %7.2f\n', c.name, gp, M2, Utw / v0, Lr, Ri, Qin, B, Qfw, hb, Lr / W);
    R(k).name = c.name; R(k).W = W; R(k).gp = gp; R(k).M2 = M2; R(k).Utw_v0 = Utw / v0; R(k).Lrho = Lr;
    R(k).Ri = Ri; R(k).Qin = Qin; R(k).B = B; R(k).Qfw = Qfw; R(k).hb = hb;
end

% ---- regime diagram ----
Wv = linspace(2, 30, 200); gv = logspace(-4, log10(3e-2), 200);
[WW, GG] = meshgrid(Wv, gv);
U = GG * hX ./ (2 * f * WW * 1e3) / v0;
fig = figure('Color', 'w', 'Position', [80 80 760 560]);
ax = axes(fig); hold(ax, 'on'); box(ax, 'on');
contourf(ax, WW, GG, log10(U), linspace(-3, 1.5, 46), 'LineStyle', 'none');
colormap(ax, cmocean('balance')); clim(ax, [-1.5 1.5]);
cb = colorbar(ax); cb.Label.String = 'log_{10}(U_{tw}/v_0)';
[cc, hc] = contour(ax, WW, GG, U, [0.25 0.5 1], 'k', 'LineWidth', 1.4); clabel(cc, hc, 'FontSize', 10);
contour(ax, WW, GG, U, [1 1], 'k', 'LineWidth', 3);
mk = {'v', '^', 's', 'o', 'o', 'p'}; col = [0.3 0.3 0.3; 0.3 0.3 0.3; 0.1 0.5 0.9; 0.9 0.4 0.1; 0.9 0.4 0.1; 0.1 0.7 0.3];
for k = 1:numel(R)
    plot(ax, R(k).W, R(k).gp, mk{k}, 'MarkerSize', 11, 'MarkerFaceColor', col(k, :), 'MarkerEdgeColor', 'k', ...
         'DisplayName', R(k).name);
end
set(ax, 'YScale', 'log', 'FontSize', 12, 'Layer', 'top'); xlim(ax, [2 30]); ylim(ax, [1e-4 3e-2]);
xlabel(ax, 'front half-width W (km)'); ylabel(ax, 'g'' (m s^{-2})');
legend(ax, findobj(ax, 'Type', 'line'), 'Location', 'southeast', 'FontSize', 9, 'Interpreter', 'none');
title(ax, sprintf('U_{tw}/v_0 = g''h/(2fWv_0),  h = %.0f m, v_0 = %.3f m/s', hX, v0), 'FontSize', 12);
text(ax, 4, 2e-2, 'thermal wind reverses the inflow', 'FontSize', 11, 'Color', 'w', 'FontWeight', 'bold');
f1 = fullfile(o.outdir, 'front_regime_Utw.png');
exportgraphics(fig, f1, 'Resolution', 150);
fprintf('Wrote %s\n', f1);
end

function v = pwl_(z, v1, v2, v3, s, z3)
z1 = -5; z2 = -15; d = 2.5;
v2 = v1 + s * (v2 - v1); v3 = v1 + s * (v3 - v1);
m12 = (v2 - v1) / (z2 - z1); m23 = (v3 - v2) / (z3 - z2);
w = @(z0) 0.5 * (1 - tanh((z - z0) / d));
w1 = w(z1); w2 = w(z2); w3 = w(z3);
v = v1 .* (1 - w1) + (v1 + m12 * (z - z1)) .* (w1 - w2) + (v2 + m23 * (z - z2)) .* (w2 - w3) + v3 .* w3;
end
