function pf_streamfunction(varargin)
% pf_streamfunction(...)   paper figure: the reference run's time-mean circulation
%
% Over c.span (default days 20-50):
%   (a-c) recirculation, the depth-integrated streamfunction
%         psi(x, y) = int_0^x V dx'  (mSv; psi = 0 at the coast), for PS_R,
%         its cape-only twin PS_cape, and their difference (the shoal's
%         part). Contours: streamlines of the depth-integrated flow; along the
%         coast psi < 0 is flow against v0 (a recirculation). Dashed: the
%         shelf-break export gate.
%   (d, e) overturning along the shoal axis y = y0,
%         Psi(x, z) = -int_{-H}^{z} (u - U/H) dz'  (m^2/s per metre of coast),
%         the cross-shelf exchange with the net transport removed (that part
%         is in psi), over the time-mean temperature; PS_R and PS_cape.
%         Solid: Psi > 0 (offshore above, onshore below); dashed: Psi < 0.
% Options: as ps_config. Writes pf_streamfunction.png/.pdf.

c = ps_config(varargin{:}); S = ps_style();
A = ps_fields(c, c.ref); B = ps_fields(c, c.ref_cape);
f = figure('Color', 'w', 'Position', [40 40 1500 1250], 'Visible', 'off');
tl = tiledlayout(f, 3, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
P = {A.psi / 1e3, B.psi / 1e3, (A.psi - B.psi) / 1e3};
ttl = {'PS\_R (cape + shoal)', 'PS\_cape (cape only)', 'shoal part: R - cape'};
iy = A.y >= c.strip * 1e3 & A.y <= A.r.Ly - c.strip * 1e3;
pm = max(abs([P{1}(:, iy); P{2}(:, iy)]), [], 'all', 'omitnan');
dm = max(abs(P{3}(:, iy)), [], 'all', 'omitnan');
for k = 1:3
    ax = nexttile(tl, 1 + 2 * (k - 1), [2 2]);
    m = pm; if k == 3, m = dm; end
    ps_map(ax, A, P{k}, S, 'cmap', S.balance, 'clim', [-m m], 'x_line', A.r.x_line / 1e3, ...
           'ylabels', k == 1, 'title', ttl{k}, 'letter', char('a' + k - 1), 'strip', c.strip, 'isobaths', []);
    lv = nice_levels_(m, 10);
    x = A.x / 1e3; y = A.y(iy) / 1e3; Q = P{k}(:, iy)';
    contour(ax, x, y, Q, lv(lv > 0), 'k-', 'LineWidth', 0.6);
    contour(ax, x, y, Q, lv(lv < 0), 'k--', 'LineWidth', 0.6);
    contour(ax, x, y, Q, [0 0], 'k-', 'LineWidth', 1.3);
    cb = colorbar(ax, 'Location', 'southoutside'); cb.FontSize = S.fs_cb;
    cb.Label.String = sprintf('\\psi, days %g-%g (mSv)', c.span); cb.Label.FontSize = S.fs_cb + 2;
end
Tc = [A.T_ax(:); B.T_ax(:)]; Tl = prctile(Tc(isfinite(Tc)), [1 99]);
Pm = max(abs([A.Psi_ax(:); B.Psi_ax(:)]), [], 'omitnan');
G = {A, B}; nm = {'PS\_R', 'PS\_cape'};
for k = 1:2
    F = G{k};
    ax = nexttile(tl, 13 + 3 * (k - 1), [1 3]); hold(ax, 'on');
    x = F.x / 1e3; z = F.z;
    hp = pcolor(ax, x, z, F.T_ax'); set(hp, 'EdgeColor', 'none');
    set(ax, 'Color', S.land); colormap(ax, S.thermal); clim(ax, Tl);
    lv = nice_levels_(Pm, 8);
    if ~(Pm > 1e-6), lv = []; end
    if ~isempty(lv)
        contour(ax, x, z, F.Psi_ax', lv(lv > 0), 'k-', 'LineWidth', 0.8);
        contour(ax, x, z, F.Psi_ax', lv(lv < 0), 'k--', 'LineWidth', 0.8);
        stp = sprintf(' (contours every %.2g m^2 s^{-1})', lv(2) - lv(1));
    else, stp = ' (none)'; end
    xline(ax, F.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    xlim(ax, [F.r.cape_length / 1e3 - 2, 65]); ylim(ax, [F.r.h_deep 0]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, 'z (m)', ''), 'letter', char('d' + k - 1), ...
            'title', sprintf('%s: overturning on the shoal axis%s', nm{k}, stp));
    cb = colorbar(ax); cb.FontSize = S.fs_cb; cb.Label.String = 'T (°C)'; cb.Label.FontSize = S.fs_cb + 2;
end
ps_save(f, c, 'pf_streamfunction', S);
end

function lv = nice_levels_(m, n)
if ~(m > 0), lv = [-1 1]; return; end
st = m / n; e = 10 ^ floor(log10(st)); nice = [1 2 5 10]; st = e * nice(find(st / e <= nice, 1));
lv = (-ceil(m / st):ceil(m / st)) * st; lv(lv == 0) = [];
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
