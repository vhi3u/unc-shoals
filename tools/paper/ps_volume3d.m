function [f, ax] = ps_volume3d(c, S, lab, r, x, y, z, A, lev, col, nms, ttl, o)
% [f, ax] = ps_volume3d(c, S, lab, r, x, y, z, A, lev, col, nms, ttl, o)   the 3-D water-column figure
%
% For pf_conversion_overlap and pf_pv_3d: one large square panel, x <= c.Xmax,
% y between the strips. The bottom as pf_bathymetry_sweep's 3-D view (the
% exact model bottom from ps_zbot, isobaths 5-40 m, a land strip x < 0 and the
% south and east cut faces in sand, the seafloor the same sand a little darker
% deep, unlit), the shelf-break gate dashed, and for each field A{i} (nx x ny
% x nz on x, y (km), z (m); 0 where dry) a see-through surface A{i} = lev(i)
% in colour col{i}, legend name nms{i}. ttl: the title. o.az_el, o.zexag: the
% view and the vertical exaggeration (daspect [1 1 zexag]). r: the run (ps_run).
% Optional in o: 'alpha' (one per surface, default 0.5), 'gridbox' (true: the
% full box with light grid lines on its walls), 'persp' (true: a perspective
% camera), 'unlit' (true: the surfaces in their pure colours). nms empty: no
% legend. 'ax': draw into this axes (its figure returned) instead of a new
% square figure. 'points' (true): in place of the surfaces, A{1} itself as
% points on a subsampled grid ('stride' [sx sy sz] cells, default [6 6 2]),
% coloured by value on 'cmap' over 'clim' and see-through by |A| ('alpha'
% min(|A| / max|clim|, 1), so the weak water fades out; nothing cut off);
% the dry cells (A == 0) left out.

if isfield(o, 'ax')
    ax = o.ax; f = ancestor(ax, 'figure'); hold(ax, 'on');
else
    f = figure('Color', 'w', 'Units', 'pixels', 'Position', [40 40 S.fig_w S.fig_w], 'Visible', 'off');   % S.fig_w square (was 1150)
    ax = axes(f, 'Position', [0.10 0.08 0.84 0.84]); hold(ax, 'on');
end

% the bottom: sand, a little darker deep; land x < 0; the cut faces dark sand
p0 = ps_bottom(c, lab);
x3 = -6:0.25:c.Xmax; y3 = y(1):0.25:y(end); [X3, Y3] = ndgrid(x3, y3);
Zb = ps_zbot(p0, X3, Y3); Zb(X3 < 0) = 0; hd = min(Zb(:));
G = 1 - 0.15 * max(min(Zb / hd, 1), 0);
Cb = G .* reshape(S.sand, 1, 1, 3);
hb = surf(ax, x3, y3, Zb', permute(Cb, [2 1 3]), 'EdgeColor', 'none', 'FaceColor', 'interp');
contour3(ax, x3, y3, Zb', [-5 -10 -20 -30 -40], 'Color', S.iso, 'LineWidth', 0.5);
zs = ps_zbot(p0, x3, y(1) * ones(size(x3))); zs(x3 < 0) = 0;
hb(2) = patch(ax, [x3 fliplr(x3)], y(1) * ones(1, 2 * numel(x3)), [zs hd * ones(size(x3))], S.sand_dark, ...
              'EdgeColor', 'none');
ze = ps_zbot(p0, c.Xmax * ones(size(y3)), y3);
hb(3) = patch(ax, c.Xmax * ones(1, 2 * numel(y3)), [y3 fliplr(y3)], [ze hd * ones(size(y3))], S.sand_dark * 0.9, ...
              'EdgeColor', 'none');

% the surfaces, or the field as points
[X, Y, Zm] = meshgrid(x, y, z(:)');
hp = gobjects(1, numel(A));
pts = isfield(o, 'points') && o.points;
if pts
    st = [6 6 2]; if isfield(o, 'stride'), st = o.stride; end
    ix = 1:st(1):numel(x); iy = 1:st(2):numel(y); iz = 1:st(3):numel(z);
    P = A{1}(ix, iy, iz); [Xs, Ys, Zs] = ndgrid(x(ix), y(iy), z(iz));
    k = P ~= 0 & isfinite(P);                                     % the water
    t = max(abs(o.clim)); al = min(abs(P(k)) / t, 1);
    [~, srt] = sort(al);                                          % the strong points drawn last, on top
    Pk = P(k); Xk = Xs(k); Yk = Ys(k); Zk = Zs(k);
    scatter3(ax, Xk(srt), Yk(srt), Zk(srt), 12, Pk(srt), 'filled', 'MarkerEdgeColor', 'none', ...
             'AlphaData', al(srt), 'MarkerFaceAlpha', 'flat');
    colormap(ax, o.cmap); clim(ax, o.clim);
end
for i = 1:numel(A) * ~pts
    V = permute(A{i}, [2 1 3]);
    fv = isosurface(X, Y, Zm, V, lev(i));
    if isempty(fv.vertices), continue; end
    al = 0.5; if isfield(o, 'alpha'), al = o.alpha(i); end
    hp(i) = patch(ax, fv, 'FaceColor', col{i}, 'EdgeColor', 'none', 'FaceAlpha', al);
    isonormals(X, Y, Zm, V, hp(i));
end

xg = r.x_line / 1e3; zg = ps_zbot(p0, xg * ones(size(y3)), y3) + 0.3;
plot3(ax, xg * ones(size(y3)), y3, zg, '--', 'Color', S.gate, 'LineWidth', 1.4);
xlim(ax, [x3(1) c.Xmax]); ylim(ax, [y(1) y(end)]); zlim(ax, [hd 1]);
view(ax, o.az_el); daspect(ax, [1 1 o.zexag]);
light(ax, 'Position', [-1 -1 2], 'Style', 'infinite'); lighting(ax, 'gouraud');
set(hb, 'FaceLighting', 'none');             % after lighting(), which lights every object: the bottom keeps its colours
ok = isgraphics(hp);
if isfield(o, 'unlit') && o.unlit, set(hp(ok), 'FaceLighting', 'none'); end
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)');
zlabel(ax, 'z (m)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
grid(ax, 'off'); box(ax, 'off');
if isfield(o, 'gridbox') && o.gridbox
    grid(ax, 'on'); box(ax, 'on'); set(ax, 'BoxStyle', 'full', 'GridColor', [0.6 0.6 0.6], 'GridAlpha', 0.35);
end
if isfield(o, 'persp') && o.persp, camproj(ax, 'perspective'); end
title(ax, ttl, 'FontSize', S.fs_title, 'FontWeight', 'bold');
if any(ok) && ~isempty(nms), legend(ax, hp(ok), nms(ok), 'Location', 'northwest', 'FontSize', S.fs, 'Box', 'off'); end
end
