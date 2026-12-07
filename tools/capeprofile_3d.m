function [Z, x, y] = capeprofile_3d(varargin)
% capeprofile_3d(...)
%
% 3-D view of the model's "capeprofile" bathymetry (dshoal_capeprofile_bottom in
% src/dshoal_diamond.jl), drawn as diamond_shoals_3d draws GEBCO: rotate it with
% the mouse. Opens two figures:
%   1  the shoal run and its cape-only twin, side by side
%   2  x-z profiles along the shoal axis and across it, and y-z across the shoal
%
% The cape (its length, angle and shoreface), the crest length and the crest's
% tip depth (-14.8 m) are fixed; the sweep varies the shoal depth, its width
% and the shelf depth:
%   'Zs'         shoal depth: the crest just off the cape point, m (0)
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

p = capeprofile_bottom();                    % the fixed cape, shoreface, break, crest length and tip
p.Zs = o.Zs; p.sigma = o.sigma; p.Zsh = o.Zsh; p.y0 = o.y0;

x = o.dx / 2:o.dx:o.Lx; y = o.dx / 2:o.dx:o.Ly;
[X, Y] = meshgrid(x, y);
Z = capeprofile_bottom(X, Y, p);
q = p; q.Zs = p.h_deep; q.tip_depth = p.h_deep;
Zc = capeprofile_bottom(X, Y, q);

% ── 3-D ──────────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [40 60 1700 800], 'Name', 'capeprofile 3-D');
if o.twin, tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
else, tl = tiledlayout(f, 1, 1, 'Padding', 'compact'); end
capeprofile_surf(nexttile(tl), X, Y, Z, p, o.vexag, o.view, sprintf('shoal: Zs %g m, \\sigma %g km, Zsh %g m', p.Zs, p.sigma, p.Zsh));
if o.twin
    capeprofile_surf(nexttile(tl), X, Y, Zc, p, o.vexag, o.view, 'cape only (the twin)');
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

