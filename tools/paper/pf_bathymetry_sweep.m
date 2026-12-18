function pf_bathymetry_sweep(varargin)
% pf_bathymetry_sweep(...)   the shelf_ref sweep's bathymetry, drawn as pf_bathymetry
%
% From the sweep table (src/sweep/params_<cluster>.toml) with ps_zbot, so it
% needs no model output. The reference run ('ref', default SH_step_Zs5_Ls40_dx500,
% the step coastal ramp) and the sweep about it, built from the reference by
% changing only the shoal: Z_s (a flat crest, tip_depth = Z_s) and L_s,
% measured from the end of the coastal ramp (x_ramp = shoreface_L on a step
% shelf), so the shoal ends at x_ramp + L_s: crest_length = x_ramp + L_s -
% taper_length (the taper held). The reference is Z_s = 'Zs_ref', L_s = 'Ls_ref':
%   left          3-D view of the reference bottom, x <= Xmax, between the
%                 strips, coloured by depth (cmocean 'deep'), land in sand,
%                 the shoal axis y = y0 in black; viewed from offshore
%   right, top    the bottom along the shoal axis for each Z_s (L_s held)
%   right, bottom the same for each L_s (Z_s held)
% the bare shelf (no shoal) in gray, the coastal ramp, Z_sh, the break and
% the deep depth marked on the reference.
% Options: as ps_config, and 'ref' (the table run whose shelf is drawn),
% 'Zs_ref' (m, -5), 'Ls_ref' (km, 40), 'Zs' (m, [-5 -10 -15]),
% 'Ls' (km, [20 30 40]), 'land_h' (m, 0). Writes pf_bathymetry_sweep.png/.pdf.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'ref', 'SH_step_Zs5_Ls40_dx500');
addParameter(ip, 'Zs_ref', -5);
addParameter(ip, 'Ls_ref', 40);
addParameter(ip, 'Zs', [-5 -10 -15]);
addParameter(ip, 'Ls', [20 30 40]);
addParameter(ip, 'land_h', 0);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
p0 = ps_bottom(c, o.ref);
variant = @(Zs, Ls) setfield(setfield(setfield(setfield(p0, 'Zs', Zs), 'tip_depth', Zs), ...
                             'crest_length', p0.x_ramp + Ls - p0.taper_length), 'Ls', Ls);     %#ok<SFLD>
pR = variant(o.Zs_ref, o.Ls_ref);
Ly = pR.Ly; y0 = pR.y0; s = c.strip; hd = pR.h_deep; base = hd;

f = figure('Color', 'w', 'Position', [40 40 1900 900], 'Visible', 'off');
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% ── 3-D reference ──────────────────────────────────────────────────────
x3 = -6:0.5:c.Xmax; y3 = s:0.5:Ly - s;
[X3, Y3] = ndgrid(x3, y3);
Z = land_(X3, Y3, pR, o.land_h);
ax = nexttile(tl, 1, [2 1]); hold(ax, 'on');
hs = surf(ax, x3, y3, Z', rgb_(Z', S, hd), 'EdgeColor', 'none', 'FaceColor', 'interp');
contour3(ax, x3, y3, Z', [-5 -10 -20 -30 -40], 'Color', S.iso, 'LineWidth', 0.5);
zs = land_(x3, s * ones(size(x3)), pR, o.land_h);
patch(ax, [x3 fliplr(x3)], s * ones(1, 2 * numel(x3)), [zs base * ones(size(x3))], S.sand_dark, ...
      'EdgeColor', 'none', 'FaceLighting', 'none');
ze = land_(c.Xmax * ones(size(y3)), y3, pR, o.land_h);
patch(ax, c.Xmax * ones(1, 2 * numel(y3)), [y3 fliplr(y3)], [ze base * ones(size(y3))], S.sand_dark * 0.9, ...
      'EdgeColor', 'none', 'FaceLighting', 'none');
xa = x3(x3 >= 0);
plot3(ax, xa, y0 * ones(size(xa)), ps_zbot(pR, xa, y0 * ones(size(xa))) + 0.3, 'k-', 'LineWidth', 1.6);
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
cb.Label.String = 'depth (m)'; cb.Label.FontSize = S.fs_cb;
title(ax, sprintf('reference: Z_s = %g m, L_s = %g km', pR.Zs, pR.Ls), 'FontSize', S.fs_title);
grid(ax, 'off'); box(ax, 'off');

% ── the two sweeps along the shoal axis ────────────────────────────────
xe = 5 * ceil(1.3 * pR.x_break / 5);
xs = (0:0.05:xe)'; yy = y0 * ones(size(xs));
zbare = ps_zbot(pR, xs, yy, 'noshoal');
sets = {o.Zs, 'Z_s', 'm', @(v) variant(v, pR.Ls), sprintf('L_s = %g km', pR.Ls); ...
        o.Ls, 'L_s', 'km', @(v) variant(pR.Zs, v), sprintf('Z_s = %g m', pR.Zs)};
for r = 1:2
    vals = sets{r, 1}; ax = nexttile(tl, 2 * r); hold(ax, 'on');
    fill(ax, [xs; flipud(xs)], [min(zbare, 0); zeros(size(xs))], [0.88 0.94 0.99], 'EdgeColor', 'none', 'HandleVisibility', 'off');
    fill(ax, [xs; flipud(xs)], [zbare; base * ones(size(xs))], S.sand, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(ax, xs, zbare, '-', 'Color', S.cape, 'LineWidth', S.lw, 'DisplayName', 'no shoal');
    cols = S.seq(numel(vals));
    for k = 1:numel(vals)
        zk = ps_zbot(sets{r, 4}(vals(k)), xs, yy);
        isref = (r == 1 && vals(k) == pR.Zs) || (r == 2 && vals(k) == pR.Ls);
        col = cols(k, :); lw = S.lw; if isref, col = S.ref; lw = 2.4; end
        plot(ax, xs, zk, '-', 'Color', col, 'LineWidth', lw, ...
             'DisplayName', sprintf('%s = %g %s%s', sets{r, 2}, vals(k), sets{r, 3}, repmat(' (ref)', 1, isref)));
    end
    yline(ax, 0, '-', 'Color', [0.3 0.55 0.85], 'LineWidth', 1, 'HandleVisibility', 'off');
    if pR.x_ramp > 0       % the end of the coastal ramp, where L_s starts
        xline(ax, pR.x_ramp, ':', 'Color', S.gate, 'LineWidth', 1.2, 'HandleVisibility', 'off');
        text(ax, pR.x_ramp + 0.5, -30, 'ramp end', 'FontSize', S.fs_text, 'VerticalAlignment', 'top');
    end
    if r == 2              % L_s of the reference, from the ramp's end
        darrow_h_(ax, pR.x_ramp + [0 pR.Ls], 3, 'k');
        text(ax, pR.x_ramp + pR.Ls / 2, 3.8, sprintf('L_s = %g km', pR.Ls), 'FontSize', S.fs_text, ...
             'FontWeight', 'bold', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
    end
    xline(ax, pR.x_break, ':', 'Color', S.gate, 'LineWidth', 1.2, 'HandleVisibility', 'off');
    text(ax, pR.x_break + 0.8, -3, 'break', 'FontSize', S.fs_text);
    if r == 1
        xz = pR.x_break - 8;
        darrow_(ax, [xz xz], [0 pR.Zsh], [0.1 0.35 0.75]);
        text(ax, xz - 0.5, pR.Zsh / 2, 'Z_{sh}', 'FontSize', S.fs_text, 'FontWeight', 'bold', ...
             'Color', [0.1 0.35 0.75], 'HorizontalAlignment', 'right');
        xd = pR.x_break + 0.6 * (xe - pR.x_break); darrow_(ax, [xd xd], [0 hd], [0.1 0.35 0.75]);
        text(ax, xd + 0.6, hd / 2, sprintf('%g m', -hd), 'FontSize', S.fs_text, 'FontWeight', 'bold', 'Color', [0.1 0.35 0.75]);
    end
    xlim(ax, [xs(1) xs(end)]); ylim(ax, [hd 11]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'z (m)');
    title(ax, sprintf('%s sweep (%s), along the shoal axis', sets{r, 2}, sets{r, 5}), 'FontSize', S.fs_title);
    legend(ax, 'Location', 'south', 'FontSize', S.fs_small, 'Box', 'off');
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
