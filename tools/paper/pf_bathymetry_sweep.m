function pf_bathymetry_sweep(varargin)
% pf_bathymetry_sweep(...)   the shelf_ref sweep's bathymetry, drawn as pf_bathymetry
%
% From the sweep table (src/sweep/params_<cluster>.toml) with ps_zbot, so it
% needs no model output. The reference run ('ref', default SH_ramp10_Zs5_Ls40_sig5_dx250,
% the step coastal ramp) and the sweep about it, built from the reference by
% changing only the shoal: Z_S (a flat crest, tip_depth = Z_S) and L_S,
% measured from the centre of the coastal ramp (x_ramp = shoreface_L / 2 on a step
% shelf), so the shoal ends at x_ramp + L_S: crest_length = x_ramp + L_S -
% taper_length (the taper held). The reference is Z_S = 'Zs_ref', L_S = 'Ls_ref':
%   left          3-D view of the reference bottom, x <= Xmax, between the
%                 strips, coloured by depth (cmocean 'deep'), land in sand,
%                 the shoal axis y = y0 in red; viewed from offshore
%   right, top    the bottom along the shoal axis for each Z_S (L_S held)
%   right, bottom the same for each L_S (Z_S held)
% The reference is red and drawn in full (ramp, shoal, shelf, break); the other
% two, blue and green, and the bare shelf, gray, only where they differ from it,
% since the ramp and the break are the same in every run. The shoals are shaded
% in darker sand. Dashed: gray the centre of the coastal ramp (where L_S
% starts), black the shelf break.
% Options: as ps_config, and 'ref' (the table run whose shelf is drawn),
% 'Zs_ref' (m, -5), 'Ls_ref' (km, 40), 'Zs' (m, [-5 -10 -15]),
% 'Ls' (km, [20 30 40]), 'land_h' (m, 0). Writes pf_bathymetry_sweep.png/.pdf.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'ref', '');
addParameter(ip, 'Zs_ref', -5);
addParameter(ip, 'Ls_ref', 40);
addParameter(ip, 'Zs', [-5 -10 -15]);
addParameter(ip, 'Ls', [20 30 40]);
addParameter(ip, 'land_h', 0);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
if isempty(o.ref), o.ref = c.ref; end
p0 = ps_bottom(c, o.ref);
variant = @(Zs, Ls) setfield(setfield(setfield(setfield(p0, 'Zs', Zs), 'tip_depth', Zs), ...
                             'crest_length', p0.x_ramp + Ls - p0.taper_length), 'Ls', Ls);     %#ok<SFLD>
pR = variant(o.Zs_ref, o.Ls_ref);
Ly = pR.Ly; y0 = pR.y0; s = c.strip; hd = pR.h_deep; base = hd;

f = figure('Color', 'w', 'Position', [40 40 S.fig_w round(S.fig_w * 1150 / 1800)], 'Visible', 'off');   % S.fig_w wide (was 1800 x 1150)
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

cref = [0.84 0.10 0.11]; coth = [0.00 0.35 0.80; 0.10 0.60 0.25];   % reference; the others

% ── 3-D reference ──────────────────────────────────────────────────────
x3 = -6:0.5:c.Xmax; y3 = s:0.5:Ly - s;
[X3, Y3] = ndgrid(x3, y3);
Z = land_(X3, Y3, pR, o.land_h);
ax = nexttile(tl, 1, [2 2]); hold(ax, 'on');
hs = surf(ax, x3, y3, Z', rgb_(Z', S, hd), 'EdgeColor', 'none', 'FaceColor', 'interp');
contour3(ax, x3, y3, Z', [-5 -10 -20 -30 -40], 'Color', S.iso, 'LineWidth', 0.5);
zs = land_(x3, s * ones(size(x3)), pR, o.land_h);
patch(ax, [x3 fliplr(x3)], s * ones(1, 2 * numel(x3)), [zs base * ones(size(x3))], S.sand_dark, ...
      'EdgeColor', 'none', 'FaceLighting', 'none');
ze = land_(c.Xmax * ones(size(y3)), y3, pR, o.land_h);
patch(ax, c.Xmax * ones(1, 2 * numel(y3)), [y3 fliplr(y3)], [ze base * ones(size(y3))], S.sand_dark * 0.9, ...
      'EdgeColor', 'none', 'FaceLighting', 'none');
xa = x3(x3 >= 0);
plot3(ax, xa, y0 * ones(size(xa)), ps_zbot(pR, xa, y0 * ones(size(xa))) + 0.3, '-', 'Color', cref, 'LineWidth', 2.4);
light(ax, 'Position', [-1 -1 2], 'Style', 'infinite'); lighting(ax, 'gouraud'); material(ax, 'dull');
hs.FaceLighting = 'none';
view(ax, 37.5, 22);
daspect(ax, [1 1 1.2]);
xlim(ax, [x3(1) c.Xmax]); ylim(ax, [s Ly - s]); zlim(ax, [hd 0]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)');
zlabel(ax, 'z (m)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
set(ax, 'ZTick', [-50 -25 0]);
colormap(ax, S.deep); clim(ax, [0 -hd]);
cb = colorbar(ax, 'Location', 'southoutside'); cb.FontSize = S.fs_cb;
cb.Label.String = 'Depth (m)'; cb.Label.FontSize = S.fs_cb;
title(ax, sprintf('Reference: Z_S = %g m, L_S = %g km', pR.Zs, pR.Ls), 'FontSize', S.fs_title);
grid(ax, 'off'); box(ax, 'off');

% ── the two sweeps along the shoal axis ────────────────────────────────
xe = 5 * ceil(1.3 * pR.x_break / 5);
xs = (0:0.05:xe)'; yy = y0 * ones(size(xs));
zbare = ps_zbot(pR, xs, yy, 'noshoal');
sets = {o.Zs, 'Z_S', 'm', @(v) variant(v, pR.Ls), sprintf('L_S = %g km', pR.Ls); ...
        o.Ls, 'L_S', 'km', @(v) variant(pR.Zs, v), sprintf('Z_S = %g m', pR.Zs)};
for r = 1:2
    vals = sets{r, 1}; ax = nexttile(tl, 3 * r); hold(ax, 'on');
    fill(ax, [xs; flipud(xs)], [min(zbare, 0); zeros(size(xs))], [0.88 0.94 0.99], 'EdgeColor', 'none', 'HandleVisibility', 'off');
    fill(ax, [xs; flipud(xs)], [zbare; base * ones(size(xs))], S.sand, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    ztop = zbare;          % the shoals, shaded: from the shelf up to the shallowest of them
    for k = 1:numel(vals), ztop = max(ztop, ps_zbot(sets{r, 4}(vals(k)), xs, yy)); end
    fill(ax, [xs; flipud(xs)], [ztop; flipud(zbare)], S.sand_dark, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    zb = zbare; zb(~above_(ztop, zbare)) = NaN;          % the shelf under the shoals
    h0 = plot(ax, xs, zb, '-', 'Color', S.cape, 'LineWidth', S.lw, 'DisplayName', 'No shoal');
    isref = vals == pR.([sets{r, 2}(1) lower(sets{r, 2}(3))]);
    cols = zeros(numel(vals), 3); cols(isref, :) = repmat(cref, nnz(isref), 1);
    cols(~isref, :) = coth(mod(0:nnz(~isref) - 1, size(coth, 1)) + 1, :);
    h = gobjects(1, numel(vals));
    for k = [find(~isref), find(isref)]      % the reference on top
        zk = ps_zbot(sets{r, 4}(vals(k)), xs, yy);
        if ~isref(k), zk(~above_(zk, zbare)) = NaN; end
        h(k) = plot(ax, xs, zk, '-', 'Color', cols(k, :), 'LineWidth', 2.4, ...
             'DisplayName', sprintf('%g %s%s', vals(k), sets{r, 3}, repmat(' (ref)', 1, isref(k))));   % the title names the sweep
    end
    yline(ax, 0, '-', 'Color', [0.3 0.55 0.85], 'LineWidth', 1, 'HandleVisibility', 'off');
    if pR.x_ramp > 0       % the centre of the coastal ramp, where L_S starts
        xline(ax, pR.x_ramp, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 2.2, 'HandleVisibility', 'off');
    end
    if r == 2              % L_S of the reference, from the ramp's centre
        darrow_h_(ax, pR.x_ramp + [0 pR.Ls], 3, 'k');
        text(ax, pR.x_ramp + pR.Ls / 2, 3.8, sprintf('L_S = %g km', pR.Ls), 'FontSize', S.fs_text, ...
             'FontWeight', 'bold', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
    end
    xline(ax, pR.x_break, '--', 'Color', 'k', 'LineWidth', 1.4, 'HandleVisibility', 'off');
    if r == 1
        xz = pR.x_break - 8;
        darrow_(ax, [xz xz], [0 pR.Zsh], 'k');
        text(ax, xz - 0.5, pR.Zsh / 2, 'Z_{sh}', 'FontSize', S.fs_text, 'FontWeight', 'bold', ...
             'Color', 'k', 'HorizontalAlignment', 'right');
        xd = pR.x_break + 0.6 * (xe - pR.x_break); darrow_(ax, [xd xd], [0 hd], 'k');
        text(ax, xd + 0.6, hd / 2, sprintf('%g m', -hd), 'FontSize', S.fs_text, 'FontWeight', 'bold', 'Color', 'k');
    end
    xlim(ax, [xs(1) xs(end)]); ylim(ax, [hd 11]); pbaspect(ax, [1.1 1 1]);   % both panels the same box and limits
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'z (m)');
    title(ax, sprintf('%s sweep (%s)', sets{r, 2}, sets{r, 5}), 'FontSize', S.fs_title);
    legend(ax, h, 'Location', 'southwest', 'FontSize', S.fs_small, 'Box', 'off');   % over the empty sand under the shelf; gray (no shoal) in the caption
end
ps_save(f, c, 'pf_bathymetry_sweep', S);
end

% ═════════════════════════════════════════════════════════════════════════
function z = land_(x, y, p, h)
z = ps_zbot(p, x, y);
on = x < 0; z(on) = h * min(1, -x(on) / 1);
end

function C = rgb_(Z, S, hd)
m = S.deep; n = size(m, 1);
k = round(1 + (n - 1) * min(max(-Z / -hd, 0), 1));
C = reshape(m(k, :), [size(Z) 3]);
land = Z >= 0;
for j = 1:3, Cj = C(:, :, j); Cj(land) = S.sand(j); C(:, :, j) = Cj; end
end

function on = above_(z, zbare)
% where z stands above the bare shelf, one point past each end so the lines join
on = z - zbare > 0.02;
on = on | [on(2:end); false] | [false; on(1:end-1)];
end

function darrow_h_(ax, xx, z, col)
plot(ax, xx, [z z], '-', 'Color', col, 'LineWidth', 1.6, 'HandleVisibility', 'off');
plot(ax, xx(1), z, '<', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
plot(ax, xx(2), z, '>', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
end

function darrow_(ax, xx, zz, col)
plot(ax, xx, zz, '-', 'Color', col, 'LineWidth', 1.6, 'HandleVisibility', 'off');
plot(ax, xx(1), max(zz), '^', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
plot(ax, xx(1), min(zz), 'v', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', 6, 'HandleVisibility', 'off');
end
