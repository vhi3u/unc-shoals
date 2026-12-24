function pf_conversion_overlap(varargin)
% pf_conversion_overlap(...)   paper figure: where the baroclinic and the barotropic conversion feed the eddies
%
% One large square panel of the reference run (or 'run'), x <= Xmax, between
% the strips, time means over c.span. 'view':
%  '3d' (default)  the whole water column (ps_energy_3d, the local conversions
%     per unit density, m^2 s^-3, every level): the bottom as pf_bathymetry_sweep
%     (the exact model bottom, isobaths, a land strip x < 0 and the cut faces in
%     sand; the seafloor the same sand, a little darker deep) and two see-through surfaces, red enclosing the water where
%     C_BC > 'level' x t and blue where C_BT > 'level' x t, t the 'pct' (99th)
%     percentile of the positive values of either, so they share one scale;
%     where they overlap both show (purple through the red and blue). Both
%     fields smoothed (3-D Gaussian, 'smooth3' [5 5 3] points) for the picture.
%     The log has the shares of the shelf's water volume where each is above
%     the level alone and where both are, and each one's share of its positive
%     shelf total that is where both are.
%  'drape' and '2d'  the depth-integrated conversions (ps_energy_maps, m^3
%     s^-3) on the bottom in 3-D or in plan view, a two-way colour scale:
%     red     C_BC (baroclinic, <w'b'>) feeds the eddies
%     blue    C_BT (barotropic, shear production)
%     purple  both, in the same place
%     gray    neither (the bottom, lighter shallow); land in sand
% Only the parts > 0 (energy to the eddies) are coloured, both on ONE scale
% t, the 'pct' (99th) percentile of the positive values of either: a colour's
% strength is min(C / t, 1). Lines: each conversion at 'level' x t (default
% 0.25), red and blue. The key (top left; right of the plan view) is the colour of every pair. Both
% fields are smoothed over 'smooth' cells (Hann, 5) for the picture only.
% Dashed: the shelf-break gate x = x_line.
% The log has the shares of the shelf (x < x_line, between the strips) where
% each is above the line alone and where both are, and the share of each
% conversion's shelf total that falls where both are.
% Options: as ps_config, and 'run', 'view' ('3d', 'drape', '2d'), 'pct',
% 'level', 'smooth' (cells, for 'drape' and '2d'), 'smooth3', 'az_el' (the
% 3-D views, [40 38]), 'zexag' (vertical exaggeration of the 3-D volume, km
% per m, 1).
% Writes pf_conversion_overlap.png ('3d'), _drape.png, _2d.png.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'run', ''); addParameter(ip, 'view', '3d'); addParameter(ip, 'pct', 99);
addParameter(ip, 'level', 0.25); addParameter(ip, 'smooth', 5); addParameter(ip, 'az_el', [40 38]);
addParameter(ip, 'smooth3', [5 5 3]); addParameter(ip, 'zexag', 1);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
lab = o.run; if isempty(lab), lab = c.ref; end
if strcmp(o.view, '3d'), volume_(c, S, lab, o); return; end
M = ps_energy_maps(c, lab);

x = M.x / 1e3; y = M.y / 1e3;
ix = x <= c.Xmax; iy = y >= c.strip & y <= max(y) - c.strip;
x = x(ix); y = y(iy); H = M.h(ix, iy);
BC = M.CBC(ix, iy) / c.rho0; BT = M.CBT(ix, iy) / c.rho0;          % m^3 s^-3
wet = H > 0 & isfinite(BC) & isfinite(BT);
BCs = smooth_(BC, o.smooth); BTs = smooth_(BT, o.smooth);
v = [BCs(wet & BCs > 0); BTs(wet & BTs > 0)];
t = max(prctile(v, o.pct), eps);
a = min(max(BCs, 0) / t, 1); b = min(max(BTs, 0) / t, 1); a(~wet) = 0; b(~wet) = 0;

% colours: the bottom's gray, then toward the mix of red and blue by the stronger one
red = [0.78 0.06 0.06]; blue = [0.06 0.22 0.82];
gr = 0.93 - 0.20 * min(H / max(H(:)), 1);
C = zeros([size(H) 3]);
m = max(a, b); s = a + b; s(s == 0) = 1;
for j = 1:3
    mix = (a * red(j) + b * blue(j)) ./ s;
    Cj = (1 - m) .* gr + m .* mix;
    Cj(H <= 0) = S.sand(j);
    C(:, :, j) = Cj;
end
Z = -H; Z(H <= 0) = 0.5;                                             % land just above the sea

is3 = strcmp(o.view, 'drape');
f = figure('Color', 'w', 'Units', 'pixels', 'Position', [40 40 1150 1150], 'Visible', 'off');
if is3, P = [0.10 0.08 0.84 0.84]; else, P = [0.08 0.08 0.62 0.86]; end   % plan view: the key goes right of it
ax = axes(f, 'Position', P); hold(ax, 'on');
hs = surf(ax, x, y, Z', permute(C, [2 1 3]), 'EdgeColor', 'none', 'FaceColor', 'interp');
lev = o.level;
line_(ax, x, y, Z, a, lev, red, is3);
line_(ax, x, y, Z, b, lev, blue, is3);
xg = M.r.x_line / 1e3; zg = interp2(x, y, Z', xg * ones(size(y)), y) + 0.3;
plot3(ax, xg * ones(size(y)), y, zg, '--', 'Color', S.gate, 'LineWidth', 1.4);
xlim(ax, [x(1) x(end)]); ylim(ax, [y(1) y(end)]);
if is3
    light(ax, 'Position', [-1 -1 2], 'Style', 'infinite'); lighting(ax, 'gouraud');
    set(hs, 'AmbientStrength', 0.75, 'DiffuseStrength', 0.45, 'SpecularStrength', 0);
    view(ax, o.az_el); daspect(ax, [1 1 1.6]); zlim(ax, [min(Z(:)) 1]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)');
    zlabel(ax, 'z (m)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
    grid(ax, 'off'); box(ax, 'off');
else
    view(ax, 2); set(ax, 'DataAspectRatio', [1 1 1]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)');
end
title(ax, 'Baroclinic and Barotropic Conversion', 'FontSize', S.fs_title, 'FontWeight', 'bold');
if is3, kp = [0.13 0.70 0.16 0.16]; else, kp = [0.78 0.66 0.16 0.16]; end
key_(f, S, red, blue, t, kp);

report_(c, M, x, y, H, BC, BT, a, b, lev, t);
nm = ['pf_conversion_overlap_' ternary_(is3, 'drape', '2d')];
if ~isempty(o.run), nm = [nm '_' lab]; end
ps_save(f, c, nm, S);
end

% ═════════════════════════════════════════════════════════════════════════
function volume_(c, S, lab, o)
% the 3-D view of the whole water column: see-through surfaces of C_BC and C_BT
E = ps_energy_3d(c, lab);
x = E.x; y = E.y; z = E.z(:)';
BC = E.CBC; BT = E.CBT; wet = isfinite(BC) & isfinite(BT);
BC(~wet) = 0; BT(~wet) = 0;
BCs = smooth3(BC, 'gaussian', o.smooth3); BTs = smooth3(BT, 'gaussian', o.smooth3);
v = [BCs(wet & BCs > 0); BTs(wet & BTs > 0)];
t = max(prctile(v, o.pct), eps); lev = o.level * t;
red = [0.80 0.06 0.06]; blue = [0.06 0.25 0.85];

f = figure('Color', 'w', 'Units', 'pixels', 'Position', [40 40 1150 1150], 'Visible', 'off');
ax = axes(f, 'Position', [0.10 0.08 0.84 0.84]); hold(ax, 'on');
% the bottom as pf_bathymetry_sweep: the exact model bottom (ps_zbot), a land
% strip x < 0 and the cut faces in sand, unlit; the seafloor in the same sand, a little darker deep
p0 = ps_bottom(c, lab);
x3 = -6:0.25:c.Xmax; y3 = y(1):0.25:y(end); [X3, Y3] = ndgrid(x3, y3);
Zb = ps_zbot(p0, X3, Y3); Zb(X3 < 0) = 0; hd = min(Zb(:));
G = 1 - 0.15 * max(min(Zb / hd, 1), 0);                         % sand, as the land, a little darker deep
Cb = G .* reshape(S.sand, 1, 1, 3);
hb = surf(ax, x3, y3, Zb', permute(Cb, [2 1 3]), 'EdgeColor', 'none', 'FaceColor', 'interp');
contour3(ax, x3, y3, Zb', [-5 -10 -20 -30 -40], 'Color', S.iso, 'LineWidth', 0.5);
zs = ps_zbot(p0, x3, y(1) * ones(size(x3))); zs(x3 < 0) = 0;
hb(2) = patch(ax, [x3 fliplr(x3)], y(1) * ones(1, 2 * numel(x3)), [zs hd * ones(size(x3))], S.sand_dark, ...
      'EdgeColor', 'none');
ze = ps_zbot(p0, c.Xmax * ones(size(y3)), y3);
hb(3) = patch(ax, c.Xmax * ones(1, 2 * numel(y3)), [y3 fliplr(y3)], [ze hd * ones(size(y3))], S.sand_dark * 0.9, ...
      'EdgeColor', 'none');
[X, Y, Zm] = meshgrid(x, y, z);
hp = gobjects(1, 2); A = {BCs, BTs}; col = {red, blue};
for i = 1:2
    V = permute(A{i}, [2 1 3]);
    fv = isosurface(X, Y, Zm, V, lev);
    if isempty(fv.vertices), continue; end
    hp(i) = patch(ax, fv, 'FaceColor', col{i}, 'EdgeColor', 'none', 'FaceAlpha', 0.5);
    isonormals(X, Y, Zm, V, hp(i));
end
xg = E.r.x_line / 1e3; zg = ps_zbot(p0, xg * ones(size(y3)), y3) + 0.3;
plot3(ax, xg * ones(size(y3)), y3, zg, '--', 'Color', S.gate, 'LineWidth', 1.4);
xlim(ax, [x3(1) c.Xmax]); ylim(ax, [y(1) y(end)]); zlim(ax, [hd 1]);
view(ax, o.az_el); daspect(ax, [1 1 o.zexag]);
light(ax, 'Position', [-1 -1 2], 'Style', 'infinite'); lighting(ax, 'gouraud');
set(hb, 'FaceLighting', 'none');             % after lighting(), which lights every object: the bottom keeps its colours
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)');
zlabel(ax, 'z (m)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
grid(ax, 'off'); box(ax, 'off');
title(ax, 'Baroclinic and Barotropic Conversion', 'FontSize', S.fs_title, 'FontWeight', 'bold');
ok = isgraphics(hp);
e = floor(log10(lev)); ls = sprintf('%.2g\\times10^{%d} m^2 s^{-3}', lev / 10 ^ e, e);
nms = {['C_{BC} > ' ls], ['C_{BT} > ' ls]};
if any(ok), legend(ax, hp(ok), nms(ok), 'Location', 'northwest', 'FontSize', S.fs, 'Box', 'off'); end

% the shares of the shelf's water volume (x < x_line), weighted by the cells' thickness
dz = reshape(E.r.dz, 1, 1, []); W = repmat(dz, numel(x), numel(y), 1) .* wet;
sh = repmat(x(:) < E.r.x_line / 1e3, 1, numel(y), numel(z)) & wet;
a = BCs >= lev & sh; b = BTs >= lev & sh; n = sum(W(sh));
fprintf('pf_conversion_overlap: %s, days %g-%g, 3-D; t = %.3g m^2/s^3, surfaces at %.3g (%.2g t)\n', lab, c.span, t, lev, o.level);
fprintf('  share of the shelf water: C_BC alone %.1f%%, C_BT alone %.1f%%, both %.1f%%\n', ...
        100 * sum(W(a & ~b)) / n, 100 * sum(W(b & ~a)) / n, 100 * sum(W(a & b)) / n);
pc = max(BC, 0) .* W; pt = max(BT, 0) .* W;
fprintf('  share of the positive shelf total where both are above the level: C_BC %.1f%%, C_BT %.1f%%\n', ...
        100 * sum(pc(a & b)) / sum(pc(sh)), 100 * sum(pt(a & b)) / sum(pt(sh)));
nm = 'pf_conversion_overlap'; if ~isempty(o.run), nm = [nm '_' lab]; end
ps_save(f, c, nm, S);
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end

function line_(ax, x, y, Z, A, lev, col, is3)
% the contour A = lev, laid on the bottom
Cc = contourc(x, y, A', [lev lev]); k = 1;
while k < size(Cc, 2)
    np = Cc(2, k); xs = Cc(1, k + 1:k + np); ys = Cc(2, k + 1:k + np); k = k + np + 1;
    if np < 8, continue; end                                      % specks
    zs = interp2(x, y, Z', xs, ys) + 0.3;
    if ~is3, zs = zs * 0 + 1; end
    plot3(ax, xs, ys, zs, '-', 'Color', col, 'LineWidth', 1.6);
end
end

function key_(f, S, red, blue, t, kp)
% the two-way colour key: C_BC across, C_BT up, each 0 .. t
n = 64; [A, B] = meshgrid(linspace(0, 1, n));
m = max(A, B); s = A + B; s(s == 0) = 1; K = zeros(n, n, 3);
for j = 1:3, K(:, :, j) = (1 - m) * 0.85 + m .* (A * red(j) + B * blue(j)) ./ s; end
k = axes(f, 'Position', kp);
image(k, [0 1], [0 1], K); set(k, 'YDir', 'normal'); axis(k, 'square');
e = floor(log10(t)); tm = t / 10 ^ e;
set(k, 'XTick', [0 1], 'YTick', [0 1], 'XTickLabel', {'0', sprintf('%.2g', tm)}, 'YTickLabel', {'0', sprintf('%.2g', tm)}, ...
       'FontSize', S.fs, 'TickDir', 'out', 'Box', 'on', 'LineWidth', S.lw_box);
xlabel(k, 'C_{BC}', 'FontSize', S.fs, 'FontWeight', 'bold'); ylabel(k, 'C_{BT}', 'FontSize', S.fs, 'FontWeight', 'bold');
title(k, sprintf('10^{%d} m^3 s^{-3}', e), 'FontSize', S.fs, 'FontWeight', 'normal');
end

function report_(c, M, x, y, H, BC, BT, a, b, lev, t)
sh = (x(:) < M.r.x_line / 1e3) & H > 0 & isfinite(BC) & isfinite(BT);
A = sh & a >= lev; B = sh & b >= lev; n = nnz(sh);
fprintf('pf_conversion_overlap: %s, days %g-%g; scale t = %.3g m^3/s^3, lines at %.2g t\n', M.label, c.span, t, lev);
fprintf('  share of the shelf: C_BC alone %.1f%%, C_BT alone %.1f%%, both %.1f%%, neither %.1f%%\n', ...
        100 * nnz(A & ~B) / n, 100 * nnz(B & ~A) / n, 100 * nnz(A & B) / n, 100 * nnz(sh & ~A & ~B) / n);
pc = max(BC, 0); pt = max(BT, 0);
fprintf('  share of the positive shelf total where both are above the line: C_BC %.1f%%, C_BT %.1f%%\n', ...
        100 * sum(pc(A & B)) / sum(pc(sh)), 100 * sum(pt(A & B)) / sum(pt(sh)));
fprintf('  shelf means (all signs): C_BC %.3g, C_BT %.3g m^3/s^3\n', mean(BC(sh)), mean(BT(sh)));
end

function B = smooth_(A, n)
% running mean over n x n cells (Hann weights), NaN left out and kept
if n <= 1, B = A; return; end
w = sin(pi * (1:n)' / (n + 1)) .^ 2; K = w * w';
m = isfinite(A); A0 = A; A0(~m) = 0;
B = conv2(A0, K, 'same') ./ conv2(double(m), K, 'same'); B(~m) = NaN;
end
