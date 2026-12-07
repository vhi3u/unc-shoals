function capeprofile_sweep_3d(varargin)
% capeprofile_sweep_3d(...)
%
% The capeprofile bathymetry's sweep as interactive subplots: one row per knob,
% one column per value, each varied from the defaults (the GEBCO fit) with the
% others held. All 3-D panels share one camera: rotate one and they all turn.
% Opens two figures:
%   1  3-D, knobs x values
%   2  profiles per knob: x-z along the shoal axis and y-z across it 8 km off
%      the point, every value overlaid on the cape-only twin
%
% The cape (length, angle, shoreface), the break, the crest length and the
% crest's tip depth are fixed. The knobs:
%   'Zs'     shoal depth: the crest just off the cape point, m ([0 -5 -10])
%   'sigma'  along-shore Gaussian width, km ([2.5 4.4 8])
%   'Zsh'    shelf depth, m ([-20 -26.3 -35])
% Display:
%   'dx'     sampling, km (0.5)
%   'xlim', 'ylim'  the box drawn, km ([0 60], [20 100])
%   'vexag'  vertical exaggeration (150)
%   'view'   [azimuth elevation] ([-35 30])
%
%   capeprofile_sweep_3d
%   capeprofile_sweep_3d('Zs', [0 -3 -6 -10])     other values (any number)

ip = inputParser;
addParameter(ip, 'Zs', [0 -5 -10]);
addParameter(ip, 'sigma', [2.5 4.4 8]);
addParameter(ip, 'Zsh', [-20 -26.3 -35]);
addParameter(ip, 'dx', 0.5);
addParameter(ip, 'xlim', [0 60]);
addParameter(ip, 'ylim', [20 100]);
addParameter(ip, 'vexag', 150);
addParameter(ip, 'view', [-35 30]);
parse(ip, varargin{:});
o = ip.Results;

knobs = {'Zs', 'sigma', 'Zsh'};
labels = struct('Zs', 'shoal depth Zs = %g m', 'sigma', '\\sigma = %g km', 'Zsh', 'shelf depth Zsh = %g m');
nc = max(cellfun(@(k) numel(o.(k)), knobs));
p0 = capeprofile_bottom();

x = o.xlim(1) + o.dx / 2:o.dx:o.xlim(2); y = o.ylim(1) + o.dx / 2:o.dx:o.ylim(2);
[X, Y] = meshgrid(x, y);

% ── 3-D ──────────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [20 40 600 * nc 330 * numel(knobs)], 'Name', 'capeprofile sweep 3-D');
tl = tiledlayout(f, numel(knobs), nc, 'TileSpacing', 'compact', 'Padding', 'compact');
axs = gobjects(0);
for r = 1:numel(knobs)
    vals = o.(knobs{r});
    for c = 1:nc
        ax = nexttile(tl, (r - 1) * nc + c);
        if c > numel(vals), axis(ax, 'off'); continue; end
        p = p0; p.(knobs{r}) = vals(c);
        ttl = sprintf(labels.(knobs{r}), vals(c));
        if isequal_(p, p0), ttl = [ttl ' (default)']; end
        capeprofile_surf(ax, X, Y, capeprofile_bottom(X, Y, p), p, o.vexag, o.view, ttl);
        xlim(ax, o.xlim); ylim(ax, o.ylim);
        delete(findobj(f, 'Type', 'ColorBar'));             % one colorbar for all, below
        axs(end+1) = ax; %#ok<AGROW>
    end
end
title(tl, sprintf(['capeprofile sweep, one knob per row from the defaults (Zs %g m, \\sigma %g km, Zsh %g m); ' ...
                   'fixed: cape %g km at %g\\circ, crest %g km to %g m, break %g km off the point; %dx vertical'], ...
              p0.Zs, p0.sigma, p0.Zsh, p0.cape_length, p0.cape_angle, p0.crest_length, p0.tip_depth, ...
              p0.break_distance, o.vexag), 'FontWeight', 'bold');
cb = colorbar(axs(end)); cb.Layout.Tile = 'east'; cb.Label.String = 'depth (m)';
camzoom(axs(1), 1.6);
setappdata(f, 'camlink', linkprop(axs, {'CameraPosition', 'CameraTarget', 'CameraUpVector', 'CameraViewAngle'}));
rotate3d(f, 'on');

% ── profiles ─────────────────────────────────────────────────────────────
g = figure('Color', 'w', 'Position', [60 60 1400 300 * numel(knobs)], 'Name', 'capeprofile sweep profiles');
tg = tiledlayout(g, numel(knobs), 2, 'TileSpacing', 'compact', 'Padding', 'compact');
xa = 0:o.dx / 2:95; ya = p0.y0 + (-30:o.dx / 2:30);
xs = p0.cape_length + 8;
for r = 1:numel(knobs)
    vals = o.(knobs{r});
    a1 = nexttile(tg); hold(a1, 'on'); a2 = nexttile(tg); hold(a2, 'on');
    cols = lines(numel(vals));
    for c = 1:numel(vals)
        p = p0; p.(knobs{r}) = vals(c);
        q = p; q.Zs = p.h_deep; q.tip_depth = p.h_deep;          % its cape-only twin
        lab = sprintf(labels.(knobs{r}), vals(c));
        plot(a1, xa, capeprofile_bottom(xa, p.y0 + 0 * xa, p), '-', 'Color', cols(c, :), 'LineWidth', 1.6, 'DisplayName', lab);
        plot(a2, ya, capeprofile_bottom(xs + 0 * ya, ya, p), '-', 'Color', cols(c, :), 'LineWidth', 1.6, 'DisplayName', lab);
        if c == 1 || strcmp(knobs{r}, 'Zsh')
            plot(a1, xa, capeprofile_bottom(xa, p.y0 + 0 * xa, q), ':', 'Color', cols(c, :), 'LineWidth', 1.2, 'HandleVisibility', 'off');
            plot(a2, ya, capeprofile_bottom(xs + 0 * ya, ya, q), ':', 'Color', cols(c, :), 'LineWidth', 1.2, 'HandleVisibility', 'off');
        end
    end
    xline(a1, p0.cape_length, '--', 'cape point', 'HandleVisibility', 'off');
    xline(a1, p0.cape_length + p0.crest_length, '--', 'crest end', 'HandleVisibility', 'off');
    xline(a1, p0.cape_length + p0.break_distance, '--', 'break', 'HandleVisibility', 'off');
    grid(a1, 'on'); grid(a2, 'on'); box(a1, 'on'); box(a2, 'on');
    xlim(a1, [0 95]); ylim(a1, [p0.h_deep - 2, 2]); xlim(a2, ya([1 end])); ylim(a2, [-40 1]);
    xlabel(a1, 'x (km)'); xlabel(a2, 'y (km)'); ylabel(a1, 'z (m)'); ylabel(a2, 'z (m)');
    title(a1, sprintf('%s: along the shoal axis (y = %g km); dotted: cape only', knobs{r}, p0.y0));
    title(a2, sprintf('%s: across the shoal, 8 km off the point (x = %g km)', knobs{r}, xs));
    legend(a1, 'Location', 'northeast'); legend(a2, 'Location', 'southwest');
end
title(tg, 'capeprofile sweep: profiles, one knob per row', 'FontWeight', 'bold');
end

function t = isequal_(p, q)
t = p.Zs == q.Zs && p.sigma == q.sigma && p.Zsh == q.Zsh;
end
