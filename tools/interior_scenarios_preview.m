function R = interior_scenarios_preview(varargin)
% INTERIOR_SCENARIOS_PREVIEW  T/S of the three proposed interior-water runs
%
%   R = interior_scenarios_preview()
%   R = interior_scenarios_preview('W', 10)
%
% Three runs, one offshore water, one front shape; only the inshore water differs:
%   b1_interior     inner = B1 (T_north_pwl, S_north_pwl, unscaled)
%   b2_interior     inner = B2 (T_south_pwl, S_south_pwl, unscaled)
%   ideal_interior  inner = B1 temperature, half the B1 salinity contrast
%                   (S_i = S_o - r (S_o - S_B1), r = 0.5): the primer's
%                   reference case, U_tw/v0 ~ 0.5 at W = 20 km
% Offshore (all three): the PT2E water, T_south_pwl with strat_scale_T 8.59,
% S_south_pwl. Blend T = T_o + (T_i - T_o) xshape(x), xshape =
% (1 - tanh((x - X)/W))/2. Linear EOS as the model runs (alpha 1.67e-4,
% beta 7.8e-4). Thermal wind referenced to v = 0 at the local bottom.
% Section at y = 140 km (straight coast) of the PT2E_Zs0_L10 bathymetry.
% Reference points: JJA and annual means of the hourly PEACH mooring CTDs
% (MATLAB/shoal_stuff/ctd/hourly-b{1,2}-ctd{1,2,3}.mat).
%
% Figure 1: profiles T(z), S(z), sigma(z) and T-S, inner / offshore / mid-front.
% Figure 2: cross-shore sections of T, S and thermal-wind v with sigma contours.

p = inputParser;
addParameter(p, 'X', 27.0); addParameter(p, 'W', 20.0);
addParameter(p, 'r', []);          % ideal salinity fraction; [] = solve for |v_tw|/v0 = 'target'
addParameter(p, 'target', 0.5);
addParameter(p, 'offshore', 'pt2e');   % 'pt2e' (B2, T x 8.59) | 'east' (T_east_pwl/S_east_pwl, unscaled)
addParameter(p, 'ysec', 140.0);
addParameter(p, 'ctddir', '/Users/victornguyen/Documents/MATLAB/shoal_stuff/ctd');
addParameter(p, 'outdir', fullfile(fileparts(mfilename('fullpath')), '..', '..', 'unc-shoals-output'));
parse(p, varargin{:}); o = p.Results;

g = 9.81; f = 8.42e-5; alpha = 1.67e-4; beta = 7.8e-4; v0 = 0.075;
dx = 0.25; xc = dx/2:dx:95; zc = -49.5:1:-0.5;
bp = struct('Zs', 0.0, 'tip_depth', -5.25, 'crest_length', 7.5, 'shoulder_length', 1.0, ...
            'taper_length', 5.0, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
            'break_distance', 22.5, 'rise_width', 1.5, 'h_deep', -50.0, ...
            'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
zb = capeprofile_bottom(xc, o.ysec + 0 * xc, bp);
[Xz, Zz] = meshgrid(xc, zc);
wet = Zz >= repmat(max(ceil(zb - 0.5) + 0.5, zc(1)), numel(zc), 1) & repmat(zb < -0.5, numel(zc), 1);
hX = -interp1(xc, zb, o.X);
xjet = bp.cape_length + bp.break_distance;
vjet = v0 * min(max(1 ./ (1 + exp(-80/150 * (Xz - 3))) - 1 + 1 ./ (1 + exp(40/150 * (Xz - xjet))), 0), 1);
vjet(~wet) = 0;

zp = (-50:0.25:0)';
B1T = @(z) pwl_(z, 20.5389, 17.8875, 14.3323, 1, -35);  B1S = @(z) pwl_(z, 32.6264, 33.7062, 33.2648, 1, -35);
B2T = @(z) pwl_(z, 24.5378, 24.3073, 23.4116, 1, -30);  B2S = @(z) pwl_(z, 35.5830, 35.9986, 36.1776, 1, -30);
switch o.offshore
    case 'pt2e', OT = @(z) pwl_(z, 24.5378, 24.3073, 23.4116, 8.59, -30); OS = @(z) B2S(z); oname = 'PT2E water (B2, T x 8.59)';
    case 'east', OT = @(z) pwl_(z, 25.0, 23.0, 21.0, 1, -45, -25);   OS = @(z) pwl_(z, 35.8, 36.0, 36.2, 1, -45, -25); oname = 'T\_east/S\_east (unscaled)';
    otherwise, error('offshore: pt2e | east');
end
sig = @(T, S) 1025 * (1 - alpha * (T - 20) + beta * (S - 35)) - 1000;
bf = @(T, S) g * (alpha * (T - 20) - beta * (S - 35));
xs = 0.5 * (1 - tanh((Xz - o.X) / o.W));
To = OT(Zz); So = OS(Zz);
vtwf = @(Ti, Si) tw_(bf(To + (Ti - To) .* xs, So + (Si - So) .* xs), wet, dx, f);
if isempty(o.r)
    o.r = fzero(@(r) abs(min(min(vtwf(B1T(Zz), OS(Zz) - r * (OS(Zz) - B1S(Zz)))))) / v0 - o.target, [0 1]);
end
fprintf('ideal_interior: salinity fraction r = %.3f\n', o.r);
sc = struct('tag', {'b1_interior', 'b2_interior', 'ideal_interior'}, ...
            'name', {'B1 interior', 'B2 interior', sprintf('Ideal interior (B1 T, %.2g x B1 \\DeltaS)', o.r)}, ...
            'Ti', {B1T, B2T, B1T}, ...
            'Si', {B1S, B2S, @(z) OS(z) - o.r * (OS(z) - B1S(z))}, ...
            'obs', {'b1', 'b2', 'b1'});

obs.b1 = mooring_(o.ctddir, 'b1'); obs.b2 = mooring_(o.ctddir, 'b2');

% ---- sections and numbers ----
bo = bf(To, So);
iO = find(xc >= 45, 1); wO = wet(:, iO);
N2o = (bo(find(wO, 1, 'last'), iO) - bo(find(wO, 1), iO)) / (zc(find(wO, 1, 'last')) - zc(find(wO, 1)));
fprintf('Offshore = %s; front X = %g km, W = %g km; h(X) = %.1f m; offshore N^2 = %.2e s^-2\n', strrep(oname, '\\', ''), o.X, o.W, hX, N2o);
fprintf('%-16s %8s %8s %8s %8s %8s %8s %7s %9s %9s %6s\n', 'run', 'dT_sfc', 'dS_sfc', 'dT_bot', 'dS_bot', ...
        'gp_sfc', 'gp_bot', 'Ri', 'vtw_sfc', 'vtw/v0', 'Q_fw');
iX = find(xc >= o.X, 1); kb = find(wet(:, iX), 1);
for k = 1:3
    Ti = sc(k).Ti(Zz); Si = sc(k).Si(Zz);
    T = To + (Ti - To) .* xs; S = So + (Si - So) .* xs;
    [v, bx] = tw_(bf(T, S), wet, dx, f);
    M2 = max(abs(bx(:)));
    Ri = max(N2o, 0) * f^2 / M2^2;
    fw = (So - S) ./ So; fw(~wet) = 0;
    Qfw = sum(vjet(:) .* fw(:)) * dx * 1e3;
    Qjet = sum(vjet(wet)) * dx * 1e3; Qtw = sum(v(wet)) * dx * 1e3;   % along-shelf transports, m^3/s
    fprintf('  %s: jet transport %.3g m^3/s, bottom-referenced thermal-wind transport %+.3g m^3/s (%.0f%% of the jet)\n', sc(k).tag, Qjet, Qtw, 100 * Qtw / Qjet);
    dTs = Ti(end, 1) - To(end, 1); dSs = Si(end, 1) - So(end, 1);
    dTb = Ti(kb, 1) - To(kb, 1);   dSb = Si(kb, 1) - So(kb, 1);
    gps = bf(Ti(end, 1), Si(end, 1)) - bf(To(end, 1), So(end, 1));
    gpb = bf(Ti(kb, 1), Si(kb, 1)) - bf(To(kb, 1), So(kb, 1));
    vs = min(v(end, :)); vmax = max(abs(v(wet)));
    fprintf('%-16s %+8.2f %+8.2f %+8.2f %+8.2f %+8.1e %+8.1e %7.3g %+9.3f %9.2f %6.0f\n', sc(k).tag, dTs, dSs, dTb, dSb, ...
            gps, gpb, Ri, vs, abs(vs) / v0, Qfw);
    T(~wet) = NaN; S(~wet) = NaN; v(~wet) = NaN;
    R(k) = struct('tag', sc(k).tag, 'T', T, 'S', S, 'v', v, 'sig', sig(T, S), 'Ri', Ri, ...
                  'vtw_sfc', vs, 'vmax', vmax, 'Qfw', Qfw, 'gp_sfc', gps, 'gp_bot', gpb); %#ok<AGROW>
end

% ---- figure 1: profiles ----
cI = [0.15 0.35 0.85]; cO = [0.85 0.3 0.1]; cM = [0.35 0.35 0.35];
fig = figure('Color', 'w', 'Position', [40 40 1500 1050]);
tl = tiledlayout(fig, 3, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
ToP = OT(zp); SoP = OS(zp);
TL = [12 26]; SL = [32 36.5];
for k = 1:3
    TiP = sc(k).Ti(zp); SiP = sc(k).Si(zp);
    TmP = 0.5 * (TiP + ToP); SmP = 0.5 * (SiP + SoP);
    ob = obs.(sc(k).obs);
    for c = 1:3
        ax = nexttile(tl, 4 * (k - 1) + c); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
        switch c
            case 1, a = TiP; bb = ToP; m = TmP; xl = 'T (°C)'; oj = ob.Tjja; oa = ob.Tann; lim = TL;
            case 2, a = SiP; bb = SoP; m = SmP; xl = 'S (psu)'; oj = ob.Sjja; oa = ob.Sann; lim = SL;
            case 3, a = sig(TiP, SiP); bb = sig(ToP, SoP); m = sig(TmP, SmP); xl = '\sigma (kg m^{-3}, linear EOS)';
                    oj = sig(ob.Tjja, ob.Sjja); oa = sig(ob.Tann, ob.Sann); lim = [20 27];
        end
        plot(ax, a, zp, '-', 'Color', cI, 'LineWidth', 2.2, 'DisplayName', 'interior (inshore)');
        plot(ax, bb, zp, '-', 'Color', cO, 'LineWidth', 2.2, 'DisplayName', 'offshore');
        plot(ax, m, zp, '--', 'Color', cM, 'LineWidth', 1.4, 'DisplayName', 'front centre x = X');
        if k < 3 || c ~= 2
            plot(ax, oa, -ob.z, 'o', 'Color', cI, 'MarkerSize', 7, 'LineWidth', 1.2, ...
                 'DisplayName', sprintf('%s annual mean (data)', upper(sc(k).obs)));
            plot(ax, oj, -ob.z, 's', 'Color', cI, 'MarkerFaceColor', cI, 'MarkerSize', 7, ...
                 'DisplayName', sprintf('%s JJA mean (data)', upper(sc(k).obs)));
        end
        yline(ax, -hX, ':', sprintf('h(X) = %.0f m', hX), 'LabelHorizontalAlignment', 'left', 'FontSize', 9, 'HandleVisibility', 'off');
        xlim(ax, lim); ylim(ax, [-50 0]); xlabel(ax, xl); set(ax, 'FontSize', 11);
        if c == 1, ylabel(ax, {sc(k).name, 'z (m)'}, 'FontWeight', 'bold'); end
        if k == 1 && c == 1, legend(ax, 'Location', 'southwest', 'FontSize', 8); end
    end
    % T-S diagram
    ax = nexttile(tl, 4 * k); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
    [Sg, Tg] = meshgrid(linspace(SL(1), SL(2), 100), linspace(TL(1), TL(2), 100));
    [cc, hc] = contour(ax, Sg, Tg, sig(Tg, Sg), 20:0.5:27, 'Color', [0.7 0.7 0.7]);
    clabel(cc, hc, 'FontSize', 7, 'Color', [0.5 0.5 0.5]);
    for xi = [0 0.12 0.5 0.88 1]   % mixing lines at chi = 1, 0.88, 0.5, 0.12, 0
        Tm = ToP + (TiP - ToP) * (1 - xi); Sm = SoP + (SiP - SoP) * (1 - xi);
        plot(ax, Sm, Tm, '-', 'Color', cI * (1 - xi) + cO * xi, 'LineWidth', 1.6);
    end
    if ~(k == 3)
        plot(ax, ob.Sann, ob.Tann, 'o', 'Color', cI, 'MarkerSize', 7, 'LineWidth', 1.2);
        plot(ax, ob.Sjja, ob.Tjja, 's', 'Color', cI, 'MarkerFaceColor', cI, 'MarkerSize', 7);
    end
    xlim(ax, SL); ylim(ax, TL); xlabel(ax, 'S (psu)'); ylabel(ax, 'T (°C)'); set(ax, 'FontSize', 11);
    title(ax, sprintf('T-S: blue interior \\rightarrow red offshore; |v_{tw}|/v_0 = %.2f', abs(R(k).vtw_sfc) / v0), 'FontSize', 10);
end
title(tl, sprintf(['Interior-water scenarios. Offshore = %s; front X = %g km, W = %g km. ' ...
    'Profiles 0-50 m; the shelf at y = %g km is %.0f m deep at X'], oname, o.X, o.W, o.ysec, hX), 'FontSize', 13);
f1 = fullfile(o.outdir, sprintf('interior_scenarios_profiles_%s_W%g.png', o.offshore, o.W));
exportgraphics(fig, f1, 'Resolution', 130); fprintf('Wrote %s\n', f1);

% ---- figure 2: sections ----
fig = figure('Color', 'w', 'Position', [40 40 1500 950]);
tl = tiledlayout(fig, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
vm = max([R.vmax]);
for k = 1:3
    sec_(tl, 3 * (k - 1) + 1, xc, zc, R(k).T, R(k).sig, TL, cmocean('thermal'), '(°C)', o.X, ...
         {sc(k).name, 'z (m)'}, 'T, \sigma');
    sec_(tl, 3 * (k - 1) + 2, xc, zc, R(k).S, R(k).sig, SL, cmocean('haline'), '(psu)', o.X, '', 'S, \sigma');
    sec_(tl, 3 * (k - 1) + 3, xc, zc, R(k).v, R(k).sig, [-vm vm], cmocean('balance'), '(m s^{-1})', o.X, '', ...
         sprintf('thermal-wind v (min %.3f m/s; inflow v_0 = %.3f)', min(R(k).v(:)), v0));
end
title(tl, sprintf('Cross-shore sections at y = %g km (straight coast), offshore = %s. Black: \\sigma every 0.5 kg m^{-3}', o.ysec, oname), 'FontSize', 13);
f2 = fullfile(o.outdir, sprintf('interior_scenarios_sections_%s_W%g.png', o.offshore, o.W));
exportgraphics(fig, f2, 'Resolution', 130); fprintf('Wrote %s\n', f2);
end

function sec_(tl, k, xc, zc, C, sg, cl, cmap, cbl, X, yl, ttl)
ax = nexttile(tl, k);
im = imagesc(ax, xc, zc, C); set(im, 'AlphaData', ~isnan(C));
set(ax, 'YDir', 'normal', 'Color', [0.85 0.85 0.85], 'Layer', 'top', 'FontSize', 11); box(ax, 'on'); hold(ax, 'on');
colormap(ax, cmap); clim(ax, cl); cb = colorbar(ax); cb.Title.String = cbl;
[cc, hc] = contour(ax, xc, zc, sg, 20:0.5:27, 'k', 'LineWidth', 0.6); clabel(cc, hc, 'FontSize', 7, 'LabelSpacing', 500);
xline(ax, X, 'k--'); xlim(ax, [0 65]); ylim(ax, [-50 0]); xlabel(ax, 'x (km)');
if isempty(yl), yticklabels(ax, []); else, ylabel(ax, yl, 'FontWeight', 'bold'); end
title(ax, ttl, 'FontSize', 11);
end

function ob = mooring_(d, name)
z = zeros(1, 3); Tj = z; Sj = z; Ta = z; Sa = z;
for i = 1:3
    s = load(fullfile(d, sprintf('hourly-%s-ctd%d.mat', name, i)));
    fn = fieldnames(s); if numel(fn) == 1, s = s.(fn{1}); end
    m = month(datetime(s.mtime, 'ConvertFrom', 'datenum'));
    js = ismember(m, [6 7 8]);
    z(i) = mean(s.depth, 'omitnan');
    Tj(i) = mean(s.wtemp(js), 'omitnan'); Sj(i) = mean(s.salin(js), 'omitnan');
    Ta(i) = mean(s.wtemp, 'omitnan');     Sa(i) = mean(s.salin, 'omitnan');
end
[ob.z, ix] = sort(z); ob.Tjja = Tj(ix); ob.Sjja = Sj(ix); ob.Tann = Ta(ix); ob.Sann = Sa(ix);
fprintf('%s CTD depths %s m; JJA T %s, S %s; annual T %s, S %s\n', upper(name), mat2str(ob.z, 3), ...
        mat2str(ob.Tjja, 4), mat2str(ob.Sjja, 4), mat2str(ob.Tann, 4), mat2str(ob.Sann, 4));
end

function [v, bx] = tw_(b, wet, dx, f)
% bottom-referenced thermal wind, dz = 1 m
bx = [diff(b(:, 1:2), 1, 2), (b(:, 3:end) - b(:, 1:end-2)) / 2, diff(b(:, end-1:end), 1, 2)] / (dx * 1e3);
bx(~wet) = 0;
v = cumsum(bx, 1) / f;
v(~wet) = 0;
end

function v = pwl_(z, v1, v2, v3, s, z3, z2)
if nargin < 7, z2 = -15; end
z1 = -5; d = 2.5;
v2 = v1 + s * (v2 - v1); v3 = v1 + s * (v3 - v1);
m12 = (v2 - v1) / (z2 - z1); m23 = (v3 - v2) / (z3 - z2);
w = @(z0) 0.5 * (1 - tanh((z - z0) / d));
w1 = w(z1); w2 = w(z2); w3 = w(z3);
v = v1 .* (1 - w1) + (v1 + m12 * (z - z1)) .* (w1 - w2) + (v2 + m23 * (z - z2)) .* (w2 - w3) + v3 .* w3;
end
