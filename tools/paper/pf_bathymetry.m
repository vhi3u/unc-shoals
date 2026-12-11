function pf_bathymetry(varargin)
% pf_bathymetry(...)   paper figure: the idealized bathymetry and what Z_s, L_s, Z_sh mean
%
% Drawn from the sweep table (src/sweep/params_paper_sweep.toml) with
% capeprofile_bottom.m, the MATLAB copy of the model's bottom, so it needs
% no model output and can be made before the sweep runs.
%   (a) 3-D view of the reference bottom (PS_R), x <= Xmax, between the strips
%   (b) plan view: depth, isobaths, and the gates: inflow and outflow rows
%       (1 km inside the strips), the shelf-break export gate x = x_line,
%       the flank gates x = X over y0 - b .. y0, and the strips (hatched)
%   (c) the bottom along the shoal axis y = y0 for the crest-depth sweep, the
%       cape-only twin, and the straight upstream shelf (y = inflow row);
%       Z_s, the tip depth and Z_sh marked
%   (d) the same for the shoal-length sweep, L_s marked
% Options: as ps_config. Writes pf_bathymetry.png/.pdf.

c = ps_config(varargin{:}); S = ps_style();
T = read_sweep_table(c.toml);
P = @(label) bottom_params_(T, label);
pR = P(c.ref);
Ly = pR.Ly; y0 = pR.y0; s = c.strip;
% 0.25 km for the plan view and transects; the lit 3-D surface on 0.5 km
% (software OpenGL under -nodisplay renders a finer lit mesh very slowly)
x = 0:0.25:c.Xmax; y = 0:0.25:Ly;
[X, Y] = ndgrid(x, y); zR = capeprofile_bottom(X, Y, pR);
x3 = 0:0.5:c.Xmax; y3 = s:0.5:Ly - s;
[X3, Y3] = ndgrid(x3, y3); z3 = capeprofile_bottom(X3, Y3, pR);
b = pR.cape_length / tand(pR.cape_angle);
xl = pR.cape_length + pR.break_distance;

f = figure('Color', 'w', 'Position', [40 40 1500 1050], 'Visible', 'off');
tl = tiledlayout(f, 2, 6, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) 3-D
ax = nexttile(tl, 1, [1 4]);
Z = z3; Z(Z >= 0) = NaN;                             % land left out
hs = surf(ax, x3, y3, Z', 'EdgeColor', 'none');
colormap(ax, flipud(S.deep)); clim(ax, [pR.h_deep 0]);
hold(ax, 'on');
contour3(ax, x3, y3, Z', [-5 -10 -20 -30 -40], 'Color', S.iso, 'LineWidth', 0.5);
plot3(ax, x, y0 * ones(size(x)), capeprofile_bottom(x, y0 * ones(size(x)), pR) + 0.3, 'k-', 'LineWidth', 1.4);
light(ax, 'Position', [-1 -1 2], 'Style', 'infinite'); lighting(ax, 'gouraud'); material(ax, 'dull');
hs.FaceLighting = 'gouraud';
view(ax, -32, 38);
daspect(ax, [1 1 2.2]);                              % 50 m of depth ~ 23 km of plan
xlim(ax, [0 c.Xmax]); ylim(ax, [s Ly - s]); zlim(ax, [pR.h_deep 0]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)', 'letter', 'a');
zlabel(ax, 'z (m)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
cb = colorbar(ax, 'Location', 'eastoutside'); cb.FontSize = S.fs_cb;
cb.Label.String = 'bottom depth (m)'; cb.Label.FontSize = S.fs_cb + 2;
grid(ax, 'off');

% (b) plan view with gates
ax = nexttile(tl, 5, [2 2]); hold(ax, 'on');
D = -zR'; D(D <= 0) = NaN;
hp = pcolor(ax, x, y, D); set(hp, 'EdgeColor', 'none');
colormap(ax, S.deep); clim(ax, [0 -pR.h_deep]); set(ax, 'Color', S.land);
contour(ax, x, y, D, [5 10 20 30 40], 'Color', S.iso, 'LineWidth', 0.5);
for ys = [0 s; Ly - s Ly]'
    patch(ax, [0 c.Xmax c.Xmax 0], [ys(1) ys(1) ys(2) ys(2)], 'w', 'FaceAlpha', 0.55, 'EdgeColor', 'none');
end
text(ax, c.Xmax / 2, s / 2, 'south relaxation strip', 'HorizontalAlignment', 'center', 'FontSize', 11);
text(ax, c.Xmax / 2, Ly - s / 2, 'north strip (tracers)', 'HorizontalAlignment', 'center', 'FontSize', 11);
g = S.gate;
plot(ax, [0 c.Xmax], (s + 1) * [1 1], '-', 'Color', [0.1 0.35 0.75], 'LineWidth', 2);
plot(ax, [0 c.Xmax], (Ly - s - 1) * [1 1], '-', 'Color', [0.75 0.2 0.1], 'LineWidth', 2);
plot(ax, xl * [1 1], [s Ly - s], '--', 'Color', g, 'LineWidth', 1.6);
patch(ax, [pR.cape_length 65 65 pR.cape_length], [y0 - b y0 - b y0 y0], [0.95 0.6 0.1], ...
      'FaceAlpha', 0.25, 'EdgeColor', [0.85 0.45 0], 'LineWidth', 1.2);
text(ax, 2, s + 4, 'inflow row', 'Color', [0.1 0.35 0.75], 'FontSize', 11, 'FontWeight', 'bold');
text(ax, 2, Ly - s - 4, 'outflow row', 'Color', [0.75 0.2 0.1], 'FontSize', 11, 'FontWeight', 'bold');
text(ax, xl + 1.5, 100, {'shelf-break', 'export gate'}, 'FontSize', 11, 'FontWeight', 'bold', 'Color', 'w');
text(ax, 27, y0 - b + 4, 'flank gates x = X', 'FontSize', 11, 'FontWeight', 'bold', 'Color', [1 0.75 0.3]);
quiver(ax, 8, 30, 0, 12, 0, 'k', 'LineWidth', 1.5, 'MaxHeadSize', 1.2);
text(ax, 9.5, 36, 'v_0', 'FontSize', 13, 'FontWeight', 'bold');
axis(ax, 'equal'); xlim(ax, [0 c.Xmax]); ylim(ax, [0 Ly]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)', 'letter', 'b');
cb = colorbar(ax, 'Location', 'southoutside'); cb.FontSize = S.fs_cb; cb.Label.String = 'depth (m)';

% (c), (d) transects along the shoal axis
xs = x(:); yy = y0 * ones(size(xs));
up = capeprofile_bottom(xs, (s + 1) * ones(size(xs)), pR);
cape = capeprofile_bottom(xs, yy, P(c.ref_cape));
sweeps = {c.sweeps(strcmp({c.sweeps.key}, 'Zs')), c.sweeps(strcmp({c.sweeps.key}, 'Ls'))};
for k = 1:2
    sw = sweeps{k};
    ax = nexttile(tl, 7 + 2 * (k - 1), [1 2]); hold(ax, 'on');
    zc = cape; zc(zc >= 0) = NaN;
    area(ax, xs, max(capeprofile_bottom(xs, yy, pR), pR.h_deep), pR.h_deep - 5, 'FaceColor', S.land, ...
         'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(ax, xs, up, '-', 'Color', [0.1 0.35 0.75], 'LineWidth', 1.4, 'DisplayName', sprintf('upstream shelf (y = %g km)', s + 1));
    plot(ax, xs, zc, '--', 'Color', S.cape, 'LineWidth', S.lw, 'DisplayName', 'cape only');
    cl = S.seq(numel(sw.labels));
    for m = 1:numel(sw.labels)
        lab = sw.labels{m}; q = P(lab);
        zz = capeprofile_bottom(xs, yy, q); zz(zz >= 0 & xs < q.cape_length) = NaN;
        col = cl(m, :); lw = S.lw; if strcmp(lab, c.ref), col = S.ref; lw = 2.4; end
        [~, sv] = ps_value(struct('Zs', q.Zs, 'Ls_km', q.crest_length + 2.5, 'iscape', false), sw.key);
        plot(ax, xs, zz, '-', 'Color', col, 'LineWidth', lw, 'DisplayName', sv);
    end
    yline(ax, 0, '-', 'Color', [0.3 0.55 0.85], 'LineWidth', 1, 'HandleVisibility', 'off');
    xline(ax, xl, '--', 'Color', S.gate, 'LineWidth', 1, 'HandleVisibility', 'off');
    if k == 1          % Z_s, tip depth, Z_sh
        q = P('PS_Zs10'); xa = pR.cape_length + 0.6;
        darrow_(ax, [xa xa], [0 q.Zs], 'k'); text(ax, xa + 0.6, q.Zs / 2, 'Z_s', 'FontSize', 14, 'FontWeight', 'bold');
        xt = pR.cape_length + pR.crest_length;
        plot(ax, xt, pR.tip_depth, 'kv', 'MarkerFaceColor', 'k', 'HandleVisibility', 'off');
        text(ax, xt + 0.7, pR.tip_depth - 1.5, 'tip depth', 'FontSize', 12);
        xz = 15; darrow_(ax, [xz xz], [0 pR.Zsh], [0.1 0.35 0.75]);
        text(ax, xz + 0.6, pR.Zsh / 2, 'Z_{sh}', 'FontSize', 14, 'FontWeight', 'bold', 'Color', [0.1 0.35 0.75]);
    else               % L_s
        zl = 3; darrow_(ax, [pR.cape_length pR.cape_length + pR.crest_length + 2.5], [zl zl] - 0, 'k');
        text(ax, pR.cape_length + (pR.crest_length + 2.5) / 2, zl + 1.6, 'L_s', 'FontSize', 14, ...
             'FontWeight', 'bold', 'HorizontalAlignment', 'center');
        xline(ax, pR.cape_length, ':', 'Color', 'k', 'HandleVisibility', 'off');
        text(ax, pR.cape_length - 0.5, -3, 'cape tip', 'FontSize', 11, 'HorizontalAlignment', 'right');
    end
    xlim(ax, [10 65]); ylim(ax, [pR.h_deep - 2 6]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'z (m)', 'letter', char('b' + k), ...
            'title', sprintf('along the shoal axis, y = %g km: %s sweep', y0, sw.name));
    legend(ax, 'Location', 'southwest', 'FontSize', 11, 'Box', 'off');
end
ps_save(f, c, 'pf_bathymetry', S);
end

% ═════════════════════════════════════════════════════════════════════════
function q = bottom_params_(T, label)
k = find(strcmp({T.run_label}, label), 1);
if isempty(k), error('pf_bathymetry: %s is not in the sweep table', label); end
t = T(k); d = capeprofile_bottom();
km = @(name, def) val_(t, name, def * 1e3) / 1e3;
m = @(name, def) val_(t, name, def);
q = struct('Zs', m('Zs', d.Zs), 'tip_depth', m('tip_depth', d.tip_depth), ...
    'crest_length', km('crest_length', d.crest_length), 'shoulder_length', km('shoulder_length', d.shoulder_length), ...
    'taper_length', km('taper_length', d.taper_length), 'sigma', km('sigma', d.sigma), 'Zsh', m('Zsh', d.Zsh), ...
    'shoreface_L', km('shoreface_L', d.shoreface_L), 'break_distance', km('break_distance', d.break_distance), ...
    'rise_width', km('rise_width', d.rise_width), 'h_deep', m('h_deep', d.h_deep), ...
    'cape_length', km('cape_length', d.cape_length), 'cape_angle', m('cape_angle', d.cape_angle), ...
    'y0', km('shoal_y0', 80), 'Ly', km('Ly', 160));
end

function v = val_(t, name, def)
if isfield(t, name) && ~isempty(t.(name)) && ~(isnumeric(t.(name)) && isnan(t.(name))), v = t.(name); else, v = def; end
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
