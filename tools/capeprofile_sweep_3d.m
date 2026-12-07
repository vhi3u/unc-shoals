function capeprofile_sweep_3d(varargin)
% capeprofile_sweep_3d(...)
%
% The capeprofile bathymetry sweep as interactive subplots: one row per knob,
% one column per value, each varied with the others held at the GEBCO fit
% (Zs 0 m, sigma 4.4 km, Zsh -26.3 m), the crest length at 'Ls0' (15 km). All 3-D panels share one
% camera: rotate one and they all turn. Opens two figures:
%   1  3-D, knobs x values
%   2  profiles per knob: x-z along the shoal axis and y-z across it 8 km off
%      the point, every value overlaid, dotted the cape-only twin
%
% The knobs (values):
%   'Zs'     shoal depth: the crest just off the cape point, m ([0 -5 -10 -15])
%   'Ls'     shoal (crest) length from the cape point, km ([10 15 20]; Diamond's
%            fit 17; 20 puts the tip at the break)
%   'Ls0'    the crest length held in the other rows, km (15)
%   'Zsh'    shelf depth, m (not swept unless in 'knobs'; [-20 -25 -30])
%   'sigma'  along-shore Gaussian width, km (4.4, not swept unless in 'knobs')
%   'knobs'  which rows to draw ({'Zs', 'Ls'}: the shelf and cape stay at the
%            GEBCO fit, only the shoal changes)
% Fixed: the cape (25 km at 34 deg), the shoreface, the crest's tip depth
% (-14.8 m) and, unless 'break_with_crest', the shelf break 21.7 km off the point.
%   'break_with_crest'  move the break with the crest end, keeping the fit's
%                       4.7 km from the crest end to the break (false)
% Display:
%   'dx' sampling, km (0.5); 'xlim', 'ylim' the box, km ([0 60], [20 100]);
%   'vexag' (150); 'view' ([-35 30])
%
%   capeprofile_sweep_3d
%   capeprofile_sweep_3d('Ls', [10 12.5 15 17.5 20])
%   capeprofile_sweep_3d('knobs', {'Zs', 'Ls', 'Zsh'})   the shelf depth too

ip = inputParser;
addParameter(ip, 'Zs', [0 -5 -10 -15]);
addParameter(ip, 'Ls', [10 15 20]);
addParameter(ip, 'Ls0', 15);                       % crest length held in the other rows, km
addParameter(ip, 'Zsh', [-20 -25 -30]);
addParameter(ip, 'sigma', 4.4);
addParameter(ip, 'knobs', {'Zs', 'Ls'});
addParameter(ip, 'break_with_crest', false);
addParameter(ip, 'dx', 0.5);
addParameter(ip, 'xlim', [0 60]);
addParameter(ip, 'ylim', [20 100]);
addParameter(ip, 'vexag', 150);
addParameter(ip, 'view', [-35 30]);
parse(ip, varargin{:});
o = ip.Results;

knobs = o.knobs;
field = struct('Zs', 'Zs', 'Ls', 'crest_length', 'Zsh', 'Zsh', 'sigma', 'sigma');
labels = struct('Zs', 'shoal depth Zs = %g m', 'Ls', 'shoal length Ls = %g km', ...
                'Zsh', 'shelf depth Zsh = %g m', 'sigma', '\\sigma = %g km');
p0 = capeprofile_bottom(); p0.crest_length = o.Ls0;   % the GEBCO fit, crest at Ls0
if ~ismember('sigma', knobs), p0.sigma = o.sigma; end
gap = p0.break_distance - p0.crest_length;       % crest end to break, 4.7 km in the fit
setp = @(p, k, v) brk_(setfield(p, field.(k), v), o.break_with_crest, gap); %#ok<SFLD>
nc = max(cellfun(@(k) numel(o.(k)), knobs));
brk = 'break 21.7 km off the point';
if o.break_with_crest, brk = sprintf('break %g km past the crest end', gap); end

x = o.xlim(1) + o.dx / 2:o.dx:o.xlim(2); y = o.ylim(1) + o.dx / 2:o.dx:o.ylim(2);
[X, Y] = meshgrid(x, y);

% ── 3-D ──────────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [20 40 340 * nc 70 + 250 * numel(knobs)], 'Name', 'capeprofile sweep 3-D');
tl = tiledlayout(f, numel(knobs), nc, 'TileSpacing', 'compact', 'Padding', 'compact');
axs = gobjects(0);
for r = 1:numel(knobs)
    vals = o.(knobs{r});
    for c = 1:nc
        ax = nexttile(tl, (r - 1) * nc + c);
        if c > numel(vals), axis(ax, 'off'); continue; end
        p = setp(p0, knobs{r}, vals(c));
        capeprofile_surf(ax, X, Y, capeprofile_bottom(X, Y, p), p, o.vexag, o.view, sprintf(labels.(knobs{r}), vals(c)));
        xlim(ax, o.xlim); ylim(ax, o.ylim);
        delete(findobj(f, 'Type', 'ColorBar'));          % one colorbar for all, below
        axs(end+1) = ax; %#ok<AGROW>
    end
end
title(tl, sprintf(['capeprofile sweep, one knob per row, the others at the GEBCO fit (Zs %g m, Ls %g km, Zsh %g m)\n' ...
                   '\\sigma %g km; fixed: cape %g km at %g\\circ, tip %g m, %s; %dx vertical'], ...
              p0.Zs, p0.crest_length, p0.Zsh, p0.sigma, p0.cape_length, p0.cape_angle, p0.tip_depth, brk, o.vexag), ...
      'FontWeight', 'bold');
cb = colorbar(axs(end)); cb.Layout.Tile = 'east'; cb.Label.String = 'depth (m)';
camzoom(axs(1), 1.5);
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
        p = setp(p0, knobs{r}, vals(c));
        q = p; q.Zs = p.h_deep; q.tip_depth = p.h_deep;          % its cape-only twin
        lab = sprintf(labels.(knobs{r}), vals(c));
        plot(a1, xa, capeprofile_bottom(xa, p.y0 + 0 * xa, p), '-', 'Color', cols(c, :), 'LineWidth', 1.6, 'DisplayName', lab);
        plot(a2, ya, capeprofile_bottom(xs + 0 * ya, ya, p), '-', 'Color', cols(c, :), 'LineWidth', 1.6, 'DisplayName', lab);
        if c == 1 || ismember(knobs{r}, {'Zsh', 'Ls'})
            plot(a1, xa, capeprofile_bottom(xa, p.y0 + 0 * xa, q), ':', 'Color', cols(c, :), 'LineWidth', 1.2, 'HandleVisibility', 'off');
            plot(a2, ya, capeprofile_bottom(xs + 0 * ya, ya, q), ':', 'Color', cols(c, :), 'LineWidth', 1.2, 'HandleVisibility', 'off');
        end
    end
    xline(a1, p0.cape_length, '--', 'cape point', 'HandleVisibility', 'off');
    if ~o.break_with_crest, xline(a1, p0.cape_length + p0.break_distance, '--', 'break', 'HandleVisibility', 'off'); end
    grid(a1, 'on'); grid(a2, 'on'); box(a1, 'on'); box(a2, 'on');
    xlim(a1, [0 95]); ylim(a1, [p0.h_deep - 2, 2]); xlim(a2, ya([1 end])); ylim(a2, [-40 1]);
    xlabel(a1, 'x (km)'); xlabel(a2, 'y (km)'); ylabel(a1, 'z (m)'); ylabel(a2, 'z (m)');
    title(a1, sprintf('%s: along the shoal axis (y = %g km); dotted: cape only', knobs{r}, p0.y0));
    title(a2, sprintf('%s: across the shoal, 8 km off the point (x = %g km)', knobs{r}, xs));
    legend(a1, 'Location', 'northeast'); legend(a2, 'Location', 'southwest');
end
title(tg, sprintf('capeprofile sweep: profiles, one knob per row (%s)', brk), 'FontWeight', 'bold');
end

function p = brk_(p, follow, gap)
if follow, p.break_distance = p.crest_length + gap; end
end
