function pf_bathymetry(varargin)
% pf_bathymetry(...)   paper figure: the reference bathymetry (PS_R)
%
% Drawn from the sweep table (src/sweep/params_paper_sweep.toml) with
% capeprofile_bottom.m, the MATLAB copy of the model's bottom, so it needs
% no model output and can be made before the sweep runs.
%   (a) 3-D view of the reference bottom, x <= Xmax, between the strips: the
%       sea floor coloured by depth (cmocean 'deep'), the land and the cape
%       filled in sand (raised 'land_h' m inland of the coast so the cape
%       reads as land), the cut faces of the block in darker sand, and the
%       shoal axis y = y0 (the transect of (b))
%   (b) the bottom along the shoal axis: sand below, water above; the
%       cape-only bottom dashed; Z_s, the tip depth, L_s, Z_sh, the shelf
%       break and the deep depth marked
% The plan view with the gates is its own figure, pf_plan_view.
% Options: as ps_config, 'land_h' (m, default 3). Writes pf_bathymetry.png/.pdf.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'land_h', 3); parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
pR = ps_bottom(c, c.ref); pC = ps_bottom(c, c.ref_cape);
Ly = pR.Ly; y0 = pR.y0; s = c.strip; hd = pR.h_deep;
xl = pR.cape_length + pR.break_distance;          % shelf-break gate
base = hd - 8;                                      % bottom of the drawn block

f = figure('Color', 'w', 'Position', [40 40 1300 1250], 'Visible', 'off');
tl = tiledlayout(f, 5, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) 3-D. One continuous surface, sea floor and land together, so the coast
% is smooth (no cell-by-cell cut-out); land rises over 1 km inland of the coast.
% 0.5 km grid: software OpenGL under -nodisplay renders a finer lit mesh slowly.
x3 = -6:0.5:c.Xmax; y3 = s:0.5:Ly - s;
[X3, Y3] = ndgrid(x3, y3);
Z = land_(X3, Y3, pR, o.land_h);
ax = nexttile(tl, 1, [3 1]); hold(ax, 'on');
hs = surf(ax, x3, y3, Z', rgb_(Z', S, hd), 'EdgeColor', 'none', 'FaceColor', 'interp');
contour3(ax, x3, y3, Z', [-5 -10 -20 -30 -40], 'Color', S.iso, 'LineWidth', 0.5);
% cut faces: the south face (y = s) and the east face (x = Xmax)
zs = land_(x3, s * ones(size(x3)), pR, o.land_h);
patch(ax, [x3 fliplr(x3)], s * ones(1, 2 * numel(x3)), [zs base * ones(size(x3))], S.sand_dark, ...
      'EdgeColor', 'none', 'FaceLighting', 'none');
ze = land_(c.Xmax * ones(size(y3)), y3, pR, o.land_h);
patch(ax, c.Xmax * ones(1, 2 * numel(y3)), [y3 fliplr(y3)], [ze base * ones(size(y3))], S.sand_dark * 0.9, ...
      'EdgeColor', 'none', 'FaceLighting', 'none');
% the shoal axis, the transect of (b)
xa = x3(x3 >= pR.cape_length);
plot3(ax, xa, y0 * ones(size(xa)), capeprofile_bottom(xa, y0 * ones(size(xa)), pR) + 0.3, 'k-', 'LineWidth', 1.6);
text(ax, c.Xmax + 1, y0, hd + 1, '(b)', 'FontSize', 13, 'FontWeight', 'bold');
light(ax, 'Position', [-1 -1 2], 'Style', 'infinite'); lighting(ax, 'gouraud'); material(ax, 'dull');
hs.FaceLighting = 'gouraud';
view(ax, -32, 38);
daspect(ax, [1 1 2.2]);                             % 50 m of depth ~ 23 km of plan
xlim(ax, [x3(1) c.Xmax]); ylim(ax, [s Ly - s]); zlim(ax, [base o.land_h + 1]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)', 'letter', 'a');
zlabel(ax, 'z (m)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
set(ax, 'ZTick', [-50 -25 0]);
colormap(ax, S.deep); clim(ax, [0 -hd]);
cb = colorbar(ax, 'Location', 'eastoutside'); cb.FontSize = S.fs_cb;
cb.Label.String = 'depth (m)'; cb.Label.FontSize = S.fs_cb + 2; cb.Direction = 'reverse';
grid(ax, 'off'); box(ax, 'off');

% (b) along the shoal axis
ax = nexttile(tl, 4, [2 1]); hold(ax, 'on');
xs = (0:0.05:65)'; yy = y0 * ones(size(xs));
zb = land_(xs, yy, pR, o.land_h);
zc = capeprofile_bottom(xs, yy, pC); zc(xs < pC.cape_length) = NaN;
fill(ax, [xs; flipud(xs)], [min(zb, 0); zeros(size(xs))], [0.88 0.94 0.99], 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill(ax, [xs; flipud(xs)], [zb; base * ones(size(xs))], S.sand, 'EdgeColor', 'none', 'HandleVisibility', 'off');
plot(ax, xs, zc, '--', 'Color', S.cape, 'LineWidth', S.lw, 'DisplayName', 'cape only');
plot(ax, xs, zb, '-', 'Color', S.ref, 'LineWidth', 2.2, 'DisplayName', 'reference (PS\_R)');
yline(ax, 0, '-', 'Color', [0.3 0.55 0.85], 'LineWidth', 1, 'HandleVisibility', 'off');
xline(ax, xl, '--', 'Color', S.gate, 'LineWidth', 1, 'HandleVisibility', 'off');
text(ax, xl + 0.5, -4, 'shelf break', 'FontSize', 12);
% Z_s at the start of the crest (an arrow when below the surface)
xc = pR.cape_length + 0.4;
if pR.Zs < -0.5
    darrow_(ax, [xc xc], [0 pR.Zs], 'k');
    text(ax, xc + 0.5, pR.Zs / 2, 'Z_s', 'FontSize', 14, 'FontWeight', 'bold');
else
    plot(ax, xc, pR.Zs, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 6, 'HandleVisibility', 'off');
    text(ax, xc + 0.6, pR.Zs + 1.8, sprintf('Z_s = %g m', pR.Zs), 'FontSize', 13, 'FontWeight', 'bold');
end
% tip depth at the end of the crest
xt = pR.cape_length + pR.crest_length;
plot(ax, xt, pR.tip_depth, 'kv', 'MarkerFaceColor', 'k', 'MarkerSize', 7, 'HandleVisibility', 'off');
text(ax, xt + 0.8, pR.tip_depth + 1.2, 'tip depth', 'FontSize', 13, 'FontWeight', 'bold');
% L_s, from the cape tip, above the water
Ls = pR.crest_length + 2.5;
darrow_(ax, pR.cape_length + [0 Ls], [6 6], 'k');
text(ax, pR.cape_length + Ls / 2, 8.2, 'L_s', 'FontSize', 14, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
xline(ax, pR.cape_length, ':', 'Color', [0.3 0.3 0.3], 'HandleVisibility', 'off');
text(ax, pR.cape_length - 0.6, -3, 'cape tip', 'FontSize', 12, 'HorizontalAlignment', 'right');
% Z_sh on the shelf inshore of the break, the deep depth offshore
xz = xl - 4;
darrow_(ax, [xz xz], [0 pR.Zsh], [0.1 0.35 0.75]);
text(ax, xz - 0.5, pR.Zsh / 2, 'Z_{sh}', 'FontSize', 14, 'FontWeight', 'bold', 'Color', [0.1 0.35 0.75], ...
     'HorizontalAlignment', 'right');
xd = 58; darrow_(ax, [xd xd], [0 hd], [0.1 0.35 0.75]);
text(ax, xd + 0.6, hd / 2, sprintf('%g m', -hd), 'FontSize', 13, 'FontWeight', 'bold', 'Color', [0.1 0.35 0.75]);
xlim(ax, [xs(1) xs(end)]); ylim(ax, [hd - 3 11]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'z (m)', 'letter', 'b', ...
        'title', sprintf('Reference bottom along the shoal axis, y = %g km', y0));
legend(ax, 'Location', 'southwest', 'FontSize', 12, 'Box', 'off');
ps_save(f, c, 'pf_bathymetry', S);
end

% ═════════════════════════════════════════════════════════════════════════
function z = land_(x, y, p, h)
% the model bottom offshore of the coast; inland, land rising to h over 1 km
z = capeprofile_bottom(x, y, p);
half_base = p.cape_length / tand(p.cape_angle);
xi = x - max(0, p.cape_length * (1 - abs(y - p.y0) / half_base));
on = xi < 0; z(on) = h * min(1, -xi(on) / 1);
end

function C = rgb_(Z, S, hd)
% true colour: depth along cmocean 'deep' at sea, sand on land
m = S.deep; n = size(m, 1);
k = round(1 + (n - 1) * min(max(-Z / -hd, 0), 1));
C = reshape(m(k, :), [size(Z) 3]);
land = Z >= 0;
for j = 1:3, Cj = C(:, :, j); Cj(land) = S.sand(j); C(:, :, j) = Cj; end
end

function darrow_(ax, xx, zz, col)
plot(ax, xx, zz, '-', 'Color', col, 'LineWidth', 1.6, 'HandleVisibility', 'off');
if diff(xx) == 0
    plot(ax, xx(1), max(zz), '^', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
    plot(ax, xx(1), min(zz), 'v', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
else
    plot(ax, min(xx), zz(1), '<', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
    plot(ax, max(xx), zz(1), '>', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
end
end
