function pf_plan_view(varargin)
% pf_plan_view(...)   spare figure: plan view of the reference bottom with the gates
%
% Drawn from the sweep table with capeprofile_bottom.m (no model output).
% Depth (cmocean 'deep'), isobaths 5-40 m, land in sand, and the analysis
% geometry: the relaxation strips (shaded), the inflow and outflow rows (1 km
% inside the strips), the shelf-break export gate x = x_line, the flank
% gates x = X over y0 - b .. y0, and the inflow direction.
% Was panel (b) of pf_bathymetry; kept as its own figure in case it is wanted.
% Options: as ps_config. Writes pf_plan_view.png/.pdf.

c = ps_config(varargin{:}); S = ps_style();
pR = ps_bottom(c, c.ref);
Ly = pR.Ly; y0 = pR.y0; s = c.strip;
x = 0:0.25:c.Xmax; y = 0:0.25:Ly;
[X, Y] = ndgrid(x, y); zR = capeprofile_bottom(X, Y, pR);
b = pR.cape_length / tand(pR.cape_angle);
xl = pR.cape_length + pR.break_distance;

f = figure('Color', 'w', 'Position', [40 40 640 1000], 'Visible', 'off');
ax = axes(f); hold(ax, 'on');
D = -zR'; D(D <= 0) = NaN;
hp = pcolor(ax, x, y, D); set(hp, 'EdgeColor', 'none');
colormap(ax, S.deep); clim(ax, [0 -pR.h_deep]); set(ax, 'Color', S.sand);
contour(ax, x, y, D, [5 10 20 30 40], 'Color', S.iso, 'LineWidth', 0.5);
for ys = [0 s; Ly - s Ly]'
    patch(ax, [0 c.Xmax c.Xmax 0], [ys(1) ys(1) ys(2) ys(2)], 'w', 'FaceAlpha', 0.55, 'EdgeColor', 'none');
end
text(ax, c.Xmax / 2, s / 2, 'south relaxation strip', 'HorizontalAlignment', 'center', 'FontSize', S.fs_text);
text(ax, c.Xmax / 2, Ly - s / 2, 'north strip (tracers)', 'HorizontalAlignment', 'center', 'FontSize', S.fs_text);
plot(ax, [0 c.Xmax], (s + 1) * [1 1], '-', 'Color', [0.1 0.35 0.75], 'LineWidth', 2);
plot(ax, [0 c.Xmax], (Ly - s - 1) * [1 1], '-', 'Color', [0.75 0.2 0.1], 'LineWidth', 2);
plot(ax, xl * [1 1], [s Ly - s], '--', 'Color', 'w', 'LineWidth', 1.6);
patch(ax, [pR.cape_length 65 65 pR.cape_length], [y0 - b y0 - b y0 y0], [0.95 0.6 0.1], ...
      'FaceAlpha', 0.15, 'EdgeColor', [0.95 0.55 0.1], 'LineWidth', 1.4);
text(ax, 2, s + 4, 'inflow row', 'Color', [0.1 0.35 0.75], 'FontSize', S.fs_text, 'FontWeight', 'bold');
text(ax, 2, Ly - s - 4, 'outflow row', 'Color', [0.75 0.2 0.1], 'FontSize', S.fs_text, 'FontWeight', 'bold');
text(ax, xl + 1.5, 100, {'shelf-break', 'export gate'}, 'FontSize', S.fs_text, 'FontWeight', 'bold', 'Color', 'w');
text(ax, 66, y0 - b / 2, {'flank', 'gates', 'x = X'}, 'FontSize', S.fs_text, 'FontWeight', 'bold', 'Color', [1 0.75 0.3]);
quiver(ax, 8, 30, 0, 12, 0, 'k', 'LineWidth', 1.5, 'MaxHeadSize', 1.2);
text(ax, 9.5, 36, 'v_0', 'FontSize', S.fs_text, 'FontWeight', 'bold');
axis(ax, 'equal'); xlim(ax, [0 c.Xmax]); ylim(ax, [0 Ly]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)');
cb = colorbar(ax, 'Location', 'southoutside'); cb.FontSize = S.fs_cb;
cb.Label.String = 'depth (m)'; cb.Label.FontSize = S.fs_cb;
ps_save(f, c, 'pf_plan_view', S);
end
