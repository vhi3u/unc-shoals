function [Z, x, y] = capeprofile_3d(varargin)
% capeprofile_3d(...)
%
% 3-D view of the model's "capeprofile" bathymetry (dshoal_capeprofile_bottom in
% src/dshoal_diamond.jl), drawn as diamond_shoals_3d draws GEBCO: rotate it with
% the mouse. Opens two figures:
%   1  the shoal run and its cape-only twin, side by side
%   2  x-z profiles along the shoal axis and across it, and y-z across the shoal
%
% The cape (its length, angle and shoreface) and the crest length are fixed;
% the sweep varies the shoal's depth, width and the shelf depth:
%   'Zs'         crest depth just off the cape point, m (0)
%   'tip_depth'  crest depth at the end of the crest, m (-14.8)
%   'sigma'      along-shore Gaussian width, km (4.4)
%   'Zsh'        shelf depth, m (-26.3)
% Everything else is the GEBCO fit (tools/hatteras_ideal_3d.m) on the RG layout:
%   'Lx', 'Ly'   domain, km (95, 160)
%   'y0'         along-shore centre of the cape and shoal, km (60)
% Display:
%   'dx'         sampling, km (0.25, the model grid)
%   'vexag'      vertical exaggeration (150, as diamond_shoals_3d)
%   'twin'       draw the cape-only twin beside the shoal run (true)
%   'view'       [azimuth elevation] ([-35 30])
%
% Returns the shoal run's bottom Z (m, ny x nx) on x, y (km).
%
%   capeprofile_3d                          the defaults
%   capeprofile_3d('Zs', -5, 'sigma', 8)    a deeper, wider shoal
%   capeprofile_3d('Zsh', -35)              a deeper shelf

ip = inputParser;
addParameter(ip, 'Zs', 0.0);
addParameter(ip, 'tip_depth', -14.8);
addParameter(ip, 'sigma', 4.4);
addParameter(ip, 'Zsh', -26.3);
addParameter(ip, 'Lx', 95);
addParameter(ip, 'Ly', 160);
addParameter(ip, 'y0', 60);
addParameter(ip, 'dx', 0.25);
addParameter(ip, 'vexag', 150);
addParameter(ip, 'twin', true);
addParameter(ip, 'view', [-35 30]);
parse(ip, varargin{:});
o = ip.Results;

% fixed: the cape, the shoreface, the break and the crest's length (km, m)
p = struct('Zs', o.Zs, 'tip_depth', o.tip_depth, 'crest_length', 17.0, 'shoulder_length', 1.0, ...
           'taper_length', 5.6, 'sigma', o.sigma, 'Zsh', o.Zsh, 'shoreface_L', 4.7, ...
           'break_distance', 21.7, 'rise_width', 5.7, 'h_deep', -50.0, ...
           'cape_length', 25.0, 'cape_angle', 34.0, 'y0', o.y0);

x = o.dx / 2:o.dx:o.Lx; y = o.dx / 2:o.dx:o.Ly;
[X, Y] = meshgrid(x, y);
Z = capeprofile_bottom(X, Y, p);
q = p; q.Zs = p.h_deep; q.tip_depth = p.h_deep;
Zc = capeprofile_bottom(X, Y, q);

% ── 3-D ──────────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [40 60 1700 800], 'Name', 'capeprofile 3-D');
if o.twin, tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
else, tl = tiledlayout(f, 1, 1, 'Padding', 'compact'); end
surf_(nexttile(tl), X, Y, Z, p, o, sprintf('shoal: Zs %g m, tip %g m, \\sigma %g km, Zsh %g m', p.Zs, p.tip_depth, p.sigma, p.Zsh));
if o.twin
    surf_(nexttile(tl), X, Y, Zc, p, o, 'cape only (the twin)');
end
title(tl, sprintf(['capeprofile bathymetry (src/dshoal\\_diamond.jl), %g x %g km at %g km, vertical exaggeration %dx; ' ...
                   'cape %g km at %g\\circ, crest %g km, break %g km off the point'], ...
                  o.Lx, o.Ly, o.dx, o.vexag, p.cape_length, p.cape_angle, p.crest_length, p.break_distance), 'FontWeight', 'bold');
rotate3d(f, 'on');

% ── profiles ─────────────────────────────────────────────────────────────
g = figure('Color', 'w', 'Position', [80 80 1500 800], 'Name', 'capeprofile profiles');
tg = tiledlayout(g, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
[~, j0] = min(abs(y - p.y0)); [~, j1] = min(abs(y - 10));                   % y = 10 km: a straight coast
ax = nexttile(tg, [1 2]); hold(ax, 'on');
plot(ax, x, Z(j0, :), 'k-', 'LineWidth', 2, 'DisplayName', sprintf('shoal axis, y = %g km', y(j0)));
plot(ax, x, Zc(j0, :), 'k:', 'LineWidth', 1.5, 'DisplayName', 'cape only, same line');
plot(ax, x, Z(j1, :), 'b-', 'LineWidth', 1.5, 'DisplayName', sprintf('straight coast, y = %g km', y(j1)));
xline(ax, p.cape_length, '--', 'cape point', 'HandleVisibility', 'off');
xline(ax, p.cape_length + p.crest_length, '--', 'crest end', 'HandleVisibility', 'off');
xline(ax, p.cape_length + p.break_distance, '--', 'break', 'HandleVisibility', 'off');
grid(ax, 'on'); box(ax, 'on'); ylim(ax, [p.h_deep - 2, 2]); xlim(ax, [0 o.Lx]);
xlabel(ax, 'x (km)'); ylabel(ax, 'z (m)'); legend(ax, 'Location', 'northeast');
title(ax, 'x-z: along the shoal axis and along a straight coast');
for sv = [8 14]
    ax = nexttile(tg); hold(ax, 'on');
    [~, i] = min(abs(x - p.cape_length - sv));
    plot(ax, y, Z(:, i), 'k-', 'LineWidth', 2, 'DisplayName', 'shoal');
    plot(ax, y, Zc(:, i), 'k:', 'LineWidth', 1.5, 'DisplayName', 'cape only');
    grid(ax, 'on'); box(ax, 'on'); xlim(ax, p.y0 + [-30 30]); ylim(ax, [min(p.Zsh, p.tip_depth) - 8, 1]);
    xlabel(ax, 'y (km)'); ylabel(ax, 'z (m)'); legend(ax, 'Location', 'southwest');
    title(ax, sprintf('y-z: across the shoal, %g km off the point (x = %g km)', sv, x(i)));
end
if nargout == 0, clear Z x y; end
end

% ═════════════════════════════════════════════════════════════════════════

function z = capeprofile_bottom(x, y, p)
% the model's bottom: _cp_bottom in src/dshoal_diamond.jl, in km and m
half_base = p.cape_length / tand(p.cape_angle);
xcst = max(0, p.cape_length * (1 - abs(y - p.y0) / half_base));
xi = x - xcst;
x_break = p.cape_length + p.break_distance;
z = p.Zsh * (1 - exp(-max(xi, 0) / p.shoreface_L)) + (p.h_deep - p.Zsh) * 0.5 * (1 + tanh((x - x_break) / p.rise_width));
if ~(p.Zs <= p.h_deep && p.tip_depth <= p.h_deep)
    s = x - p.cape_length;
    sc = min(max(s, 0), p.crest_length);
    crest = (p.Zs + (p.tip_depth - p.Zs) * sc / p.crest_length) .* (1 - exp(-max(s, 0) / p.shoulder_length));
    t = ones(size(s));
    o = s > p.crest_length; t(o) = 0.5 * (1 + cos(pi * min((s(o) - p.crest_length) / p.taper_length, 1)));
    i = s < 0; t(i) = 0.5 * (1 + cos(pi * min(-s(i) / p.taper_length, 1)));
    z = z + max(0, crest - z) .* t .* exp(-(y - p.y0) .^ 2 / (2 * p.sigma ^ 2));
end
z(xi < 0) = 0;
end

function surf_(ax, X, Y, Z, p, o, ttl)
hold(ax, 'on');
land = Z >= 0;
zf = p.h_deep;
cm = depth_cmap_();
idx = round(1 + (size(cm, 1) - 1) * (Z - zf) / (0 - zf));
idx = min(max(idx, 1), size(cm, 1));
RGB = reshape(cm(idx, :), [size(Z) 3]);
sand = reshape([0.82 0.74 0.58], 1, 1, 3);
RGB(repmat(land, 1, 1, 3)) = repmat(sand, nnz(land), 1, 1);
hs = surf(ax, X, Y, Z, RGB, 'EdgeColor', 'none', 'FaceColor', 'interp');
colormap(ax, cm); clim(ax, [zf 0]);
cb = colorbar(ax); cb.Label.String = 'depth (m)';
for lev = [-5 -10 -15 -20 -25 -30 -40]
    Cm = contourc(X(1, :), Y(:, 1), Z, [lev lev]);
    k = 1;
    while k < size(Cm, 2)
        npt = Cm(2, k); xy = Cm(:, k+1:k+npt); k = k + npt + 1;
        if npt < 15, continue; end
        plot3(ax, xy(1, :), xy(2, :), lev * ones(1, npt) + 0.3, 'k-', 'LineWidth', 0.5);
    end
end
plot3(ax, p.cape_length, p.y0, 1, 'kp', 'MarkerSize', 16, 'MarkerFaceColor', 'y');
daspect(ax, [1 1 1 / o.vexag * 1000]);
axis(ax, 'tight'); zlim(ax, [zf 5]);
view(ax, o.view);
lighting(ax, 'gouraud'); camlight(ax, 'headlight'); material(hs, 'dull');
xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)'); zlabel(ax, 'z (m)');
title(ax, ttl); grid(ax, 'on'); box(ax, 'on');
end

function cm = depth_cmap_()
% as diamond_shoals_3d: deep navy -> blue -> teal -> pale sand at the surface
c = [0.05 0.10 0.30; 0.10 0.30 0.60; 0.15 0.55 0.75; 0.40 0.75 0.75; 0.75 0.90 0.80; 0.97 0.95 0.80];
cm = interp1(linspace(0, 1, size(c, 1)), c, linspace(0, 1, 256));
end
