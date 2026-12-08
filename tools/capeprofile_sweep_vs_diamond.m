function T = capeprofile_sweep_vs_diamond(varargin)
% CAPEPROFILE_SWEEP_VS_DIAMOND  the capeprofile shoal sweep against GEBCO Diamond Shoals
%
%   T = capeprofile_sweep_vs_diamond
%   capeprofile_sweep_vs_diamond('Zs', [0 -4 -8 -12])
%
% The sweep, on the capeprofile bottom (capeprofile_bottom.m), two rows:
%   depth   Zs = crest depth at the cape point ('Zs', [0 -5 -10 -15] m), at Ls0
%   length  Ls = shoal length ('Ls', [10 15 20] km), at Zs0
% Every shoal has the same shape: a crest falling 'slope' m/km from Zs at the
% point (Diamond's 0.7 m/km), then a cosine taper 'taper' km long onto the
% shelf. Ls is measured to the middle of the taper: the model's crest_length
% is Ls - taper/2 and its tip_depth Zs - slope * crest_length. The shelf break
% is the same for every run: 'break' km off the point, tanh width 'rise'.
% The defaults fit GEBCO Diamond's straight-axis profile (rms ~1 m, 5-30 km
% off the point): Diamond's crest is about -2 m near the point and -14 m 17 km
% out, its front tapers over ~5 km and the bottom passes -30 m 21.4 km out.
%
% Diamond Shoals: GEBCO 2026, smoothed 1 km, its crest traced as in
% carolina_shoals, turned so the shoal axis (135.5 deg) runs along +x with Cape
% Hatteras on the model's cape point (x = cape_length, y = y0). The traced crest
% is drawn to 20 km only: past the shoal's end the trace slides sideways along
% the shelf edge. The straight axis is the comparison past it.
%
% Opens and writes to <outdir>:
%   capeprofile_sweep_vs_diamond_3d.png        GEBCO Diamond and every run in
%                                             3-D, one camera
%   capeprofile_sweep_vs_diamond_profiles.png  along the axis, each row with
%                                             Diamond; across the shoal at 'xs'
%                                             km off the point (depth row)
% and returns the runs (model parameters, peak relief over the cape-only bottom).
%
% Options: 'Zs', 'Ls', 'Zs0' (0 m), 'Ls0' (20 km), 'slope' (0.7 m/km), 'taper'
% (5 km), 'break' (22.5 km), 'rise' (1.5 km), 'xs' ([5 10 15] km), 'vexag'
% (150), 'view' ([-35 30]), 'outdir' (../unc-shoals-output), 'file' (GEBCO 2026).

here = fileparts(mfilename('fullpath'));
ip = inputParser;
addParameter(ip, 'Zs', [0 -5 -10 -15]);
addParameter(ip, 'Ls', [10 15 20]);
addParameter(ip, 'Zs0', 0);
addParameter(ip, 'Ls0', 20);
addParameter(ip, 'slope', 0.7);
addParameter(ip, 'taper', 5);
addParameter(ip, 'break', 22.5);
addParameter(ip, 'rise', 1.5);
addParameter(ip, 'xs', [5 10 15]);
addParameter(ip, 'vexag', 150);
addParameter(ip, 'view', [-35 30]);
out0 = fullfile(here, '..', '..', 'unc-shoals-output'); if ~isfolder(out0), out0 = fullfile(here, '..', 'plots'); end
addParameter(ip, 'outdir', out0);
addParameter(ip, 'file', fullfile(here, '..', 'GEBCO_01_Dec_2026_a0dfba029c18', 'gebco_2026_n36.0_s32.0_w-79.0_e-74.0.nc'));
parse(ip, varargin{:});
o = ip.Results;

% Diamond, traced and smoothed as carolina_shoals does
[~, M] = carolina_shoals('file', o.file, 'model_Ls', [], 'outdir', o.outdir);
close(findobj('Type', 'figure', 'Name', 'Carolina cape shoals'));
d = M(1); m = d.m;
F = griddedInterpolant({d.yn, d.xe}, d.Zc, 'linear', 'none');
p = capeprofile_bottom();
p.break_distance = o.break; p.rise_width = o.rise; p.taper_length = o.taper;
phi = m.az0 - 90;                                  % turns the shoal axis onto +x
P0 = m.P(1, :);                                    % the cape point (east, north), km
real_ = @(X, Y) F(-(X - p.cape_length) * sind(phi) + (Y - p.y0) * cosd(phi) + P0(2), ...
                    (X - p.cape_length) * cosd(phi) + (Y - p.y0) * sind(phi) + P0(1));
q0 = p; q0.Zs = p.h_deep; q0.tip_depth = p.h_deep;  % the cape-only twin
run_ = @(Zs, Ls) setfield(setfield(setfield(p, 'Zs', Zs), 'crest_length', Ls - o.taper / 2), ...
                          'tip_depth', Zs - o.slope * (Ls - o.taper / 2)); %#ok<SFLD>

% the runs and their peak relief over the cape-only bottom
xa = 20:0.05:60; zc = capeprofile_bottom(xa, p.y0 + 0 * xa, q0);
rows = {};
for k = 1:numel(o.Zs), rows(end+1, :) = {'depth', o.Zs(k), o.Ls0}; end %#ok<AGROW>
for k = 1:numel(o.Ls), rows(end+1, :) = {'length', o.Zs0, o.Ls(k)}; end %#ok<AGROW>
nr = size(rows, 1); crest = zeros(nr, 1); tip = crest; H = crest; xH = crest;
for k = 1:nr
    q = run_(rows{k, 2}, rows{k, 3});
    r = capeprofile_bottom(xa, p.y0 + 0 * xa, q) - zc; [H(k), i] = max(r);
    crest(k) = q.crest_length; tip(k) = q.tip_depth; xH(k) = xa(i) - p.cape_length;
end
T = table(rows(:, 1), cell2mat(rows(:, 2)), cell2mat(rows(:, 3)), crest, tip, H, xH, ...
          'VariableNames', {'row', 'Zs_m', 'Ls_km', 'crest_length_km', 'tip_depth_m', 'peak_relief_m', 'peak_at_km'});
disp(T);
use = (xa - p.cape_length) >= 5 & (xa - p.cape_length) <= 30;
zr = real_(xa(use), p.y0 + 0 * xa(use)); ok = zr > p.h_deep + 2;
zm = capeprofile_bottom(xa(use), p.y0 + 0 * xa(use), run_(-2, 20));
fprintf('Diamond straight axis vs the model at Zs -2 m, Ls 20 km, 5-30 km off the point: rms %.2f m\n', ...
        sqrt(mean((zm(ok) - zr(ok)) .^ 2)));
setup = sprintf('crest %g m/km, taper %g km, break %g km off the point (rise %g km)', o.slope, o.taper, o.break, o.rise);

% ── 3-D ──────────────────────────────────────────────────────────────────
x = 0.25:0.5:60; y = 20.25:0.5:100; [X, Y] = meshgrid(x, y);
ZR = real_(X, Y); ZR(isnan(ZR)) = 0; ZR = max(ZR, p.h_deep);
nZ = numel(o.Zs); nL = numel(o.Ls); nc = max(nZ, nL + 1);
f = figure('Color', 'w', 'Position', [20 40 380 * nc 900], 'Name', 'capeprofile sweep vs GEBCO Diamond 3-D');
tl = tiledlayout(f, 2, nc, 'TileSpacing', 'compact', 'Padding', 'compact');
axs = gobjects(0);
for k = 1:nr
    if k <= nZ, ax = nexttile(tl, k); else, ax = nexttile(tl, nc + 1 + (k - nZ)); end
    q = run_(rows{k, 2}, rows{k, 3});
    capeprofile_surf(ax, X, Y, capeprofile_bottom(X, Y, q), q, o.vexag, o.view, ...
                     sprintf('Zs %g m, Ls %g km (relief %.0f m)', rows{k, 2}, rows{k, 3}, H(k)));
    xlim(ax, [0 60]); ylim(ax, [20 100]); axs(end+1) = ax; %#ok<AGROW>
end
ax = nexttile(tl, nc + 1);
capeprofile_surf(ax, X, Y, ZR, p, o.vexag, o.view, 'GEBCO 2026 Diamond Shoals');
xlim(ax, [0 60]); ylim(ax, [20 100]); axs(end+1) = ax;
delete(findobj(f, 'Type', 'ColorBar'));
cb = colorbar(axs(1)); cb.Layout.Tile = 'east'; cb.Label.String = 'depth (m)';
camzoom(axs(1), 1.1);
setappdata(f, 'camlink', linkprop(axs, {'CameraPosition', 'CameraTarget', 'CameraUpVector', 'CameraViewAngle'}));
rotate3d(f, 'on');
title(tl, sprintf(['top: shoal depth Zs at Ls %g km; bottom: GEBCO Diamond (turned to +x) and shoal length Ls at Zs %g m\n' ...
                   '%s; %dx vertical'], o.Ls0, o.Zs0, setup, o.vexag), 'FontWeight', 'bold');

% ── profiles ─────────────────────────────────────────────────────────────
g = figure('Color', 'w', 'Position', [40 60 1700 1150], 'Name', 'capeprofile sweep vs GEBCO Diamond profiles');
nx = numel(o.xs);
tg = tiledlayout(g, 3, nx, 'TileSpacing', 'compact', 'Padding', 'compact');
ya = p.y0 + (-25:0.05:25);
for rw = ["depth" "length"]
    a1 = nexttile(tg, [1 nx]); hold(a1, 'on');
    ks = find(strcmp(rows(:, 1), rw)); cols = lines(numel(ks));
    for j = 1:numel(ks)
        k = ks(j); q = run_(rows{k, 2}, rows{k, 3});
        plot(a1, xa, capeprofile_bottom(xa, p.y0 + 0 * xa, q), 'Color', cols(j, :), 'LineWidth', 1.6, ...
             'DisplayName', sprintf('Zs %g m, Ls %g km (crest to %.1f m at %.1f km; relief %.1f m)', ...
                                    rows{k, 2}, rows{k, 3}, q.tip_depth, q.crest_length, H(k)));
        if rw == "length", xline(a1, p.cape_length + rows{k, 3}, ':', 'Color', cols(j, :), 'HandleVisibility', 'off'); end
    end
    plot(a1, xa, zc, 'k:', 'LineWidth', 1.2, 'DisplayName', 'cape only');
    st = m.s <= 20;
    plot(a1, p.cape_length + m.s(st), m.za(st), 'k-', 'LineWidth', 2.4, 'DisplayName', 'GEBCO Diamond, traced crest (to 20 km)');
    plot(a1, xa, real_(xa, p.y0 + 0 * xa), '--', 'Color', [0.35 0.35 0.35], 'LineWidth', 2, 'DisplayName', 'GEBCO Diamond, straight axis');
    xline(a1, p.cape_length, '--', 'cape point', 'HandleVisibility', 'off');
    xline(a1, p.cape_length + p.break_distance, '-.', 'break', 'HandleVisibility', 'off');
    grid(a1, 'on'); box(a1, 'on'); xlim(a1, [20 60]); ylim(a1, [p.h_deep - 2 2]); legend(a1, 'Location', 'southwest');
    xlabel(a1, 'x (km), along the shoal axis'); ylabel(a1, 'z (m)');
    if rw == "depth"
        title(a1, sprintf('shoal depth Zs (crest depth at the point), Ls %g km: along the shoal axis', o.Ls0));
    else
        title(a1, sprintf('shoal length Ls (to the middle of the taper; dotted), Zs %g m: along the shoal axis', o.Zs0));
    end
end
ks = find(strcmp(rows(:, 1), 'depth')); cols = lines(numel(ks));
for xs = o.xs
    a = nexttile(tg); hold(a, 'on');
    for j = 1:numel(ks)
        k = ks(j);
        plot(a, ya, capeprofile_bottom(p.cape_length + xs + 0 * ya, ya, run_(rows{k, 2}, rows{k, 3})), 'Color', cols(j, :), ...
             'LineWidth', 1.6, 'DisplayName', sprintf('Zs %g m', rows{k, 2}));
    end
    plot(a, ya, capeprofile_bottom(p.cape_length + xs + 0 * ya, ya, q0), 'k:', 'LineWidth', 1.2, 'DisplayName', 'cape only');
    plot(a, ya, real_(p.cape_length + xs + 0 * ya, ya), 'k-', 'LineWidth', 2.4, 'DisplayName', 'GEBCO Diamond');
    grid(a, 'on'); box(a, 'on'); ylim(a, [-35 1]); xlim(a, ya([1 end]));
    xlabel(a, 'y (km), across the shoal'); ylabel(a, 'z (m)'); legend(a, 'Location', 'southwest');
    title(a, sprintf('depth row across the shoal, %g km off the point', xs));
end
title(tg, sprintf('capeprofile sweep vs GEBCO 2026 Diamond Shoals (black, smoothed 1 km); %s', setup), 'FontWeight', 'bold');

if ~isfolder(o.outdir), mkdir(o.outdir); end
f3 = fullfile(o.outdir, 'capeprofile_sweep_vs_diamond_3d.png');
fp = fullfile(o.outdir, 'capeprofile_sweep_vs_diamond_profiles.png');
exportgraphics(f, f3, 'Resolution', 110); exportgraphics(g, fp, 'Resolution', 110);
fprintf('Wrote %s\n      %s\n', f3, fp);
end
