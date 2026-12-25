function pf_cross_shelf_ensemble(varargin)
% pf_cross_shelf_ensemble(...)   paper figure: cross-shelf transport against y, several x at once
%
% pf_cross_shelf_u's line plots for the shoal-depth (Z_S) and shoal-length
% (L_S) sweeps at several x ('xs', default 45, 55, 65 km): the depth-integrated
% cross-shelf transport U = int u dz (m^2/s, > 0 offshore, time mean over
% c.span) against y. Colour: the run, as pf_cross_shelf_u (PS_R red, the
% others green and blue). The shoal centre y0 dotted.
%   'layout' 'overlay' (default) one square panel per sweep, every x overlaid,
%            the x by line style (dotted, dashed, solid: inshore to offshore);
%            legend top right, the runs then the x
%            'perx' one wide panel per x (rows) and sweep (columns), stacked
%            on a shared y axis (tick labels on the bottom row only), the x
%            in each panel's top-left corner, one vertical range per column;
%            legend in the top row
% Options: as ps_config, and 'xs' (km), 'layout'. Writes
% pf_cross_shelf_ensemble.png (overlay) or pf_cross_shelf_ensemble_perx.png.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'xs', [45 55 65]); addParameter(ip, 'layout', 'overlay'); parse(ip, varargin{:});
xs = ip.Results.xs(:)'; perx = strcmp(ip.Results.layout, 'perx');
c = ps_config(varargin{:}); S = ps_style();
sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls'}));
Q = cell(1, numel(sw));
for k = 1:numel(sw), Q{k} = cellfun(@(l) try_(c, l), sw(k).labels, 'UniformOutput', false); end
sty = {':', '--', '-', '-.'};

if ~perx
    side = 520;
    [f, pos] = ps_layout(side * ones(1, numel(sw)), side, 'gx', 150, 'margin', [130 100 40 60]);
    for k = 1:numel(sw)
        ax = axes(f, 'Position', pos(1, k)); hold(ax, 'on');
        [hl, nm, q0] = lines_(ax, c, S, sw(k), Q{k}, xs, sty);
        if isempty(q0), axis(ax, 'off'); continue; end
        for i = 1:numel(xs)                                        % the x key, by line style
            hl(end + 1) = plot(ax, NaN, NaN, sty{i}, 'Color', 'k', 'LineWidth', S.lw_line); %#ok<AGROW>
            nm{end + 1} = sprintf('x = %g km', xs(i)); %#ok<AGROW>
        end
        frame_(ax, c, S, q0, true, k == 1, [upper(sw(k).name(1)) sw(k).name(2:end)]);
        legend(ax, hl, nm, 'Location', 'northeast', 'FontSize', S.fs_small, 'Box', 'off');
        ax.Position = pos(1, k);
    end
    ps_save(f, c, 'pf_cross_shelf_ensemble', S);
    return
end

% one panel per x and sweep, stacked on a shared y axis
[f, pos] = ps_layout(620 * ones(1, numel(sw)), 230 * ones(1, numel(xs)), 'gx', 150, 'gy', 22, ...
                     'margin', [130 100 40 60]);
for k = 1:numel(sw)
    axs = gobjects(1, numel(xs));
    for i = 1:numel(xs)
        ax = axes(f, 'Position', pos(i, k)); hold(ax, 'on'); axs(i) = ax;
        [hl, nm, q0] = lines_(ax, c, S, sw(k), Q{k}, xs(i), {'-'});
        if isempty(q0), axis(ax, 'off'); continue; end
        ttl = ''; if i == 1, ttl = [upper(sw(k).name(1)) sw(k).name(2:end)]; end
        frame_(ax, c, S, q0, i == numel(xs), k == 1, ttl);
        text(ax, 0.02, 0.92, sprintf('x = %g km', xs(i)), 'Units', 'normalized', 'FontSize', S.fs, ...
             'FontWeight', 'bold', 'VerticalAlignment', 'top');
        if i == 1, legend(ax, hl, nm, 'Location', 'northeast', 'FontSize', S.fs_small, 'Box', 'off'); end
        ax.Position = pos(i, k);
    end
    ok = isgraphics(axs) & arrayfun(@(a) isgraphics(a) && strcmp(a.Visible, 'on'), axs);
    if any(ok)                                                     % one vertical range per column
        yl = cell2mat(arrayfun(@(a) ylim(a), axs(ok)', 'UniformOutput', false));
        set(axs(ok), 'YLim', [min(yl(:, 1)) max(yl(:, 2))]);
    end
end
ps_save(f, c, 'pf_cross_shelf_ensemble_perx', S);
end

function [hl, nm, q0] = lines_(ax, c, S, sw, Qk, xs, sty)
% the runs of one sweep at each x of xs (line style sty{i}); legend handles: the runs
red = [0.80 0.06 0.06]; oth = [0.06 0.25 0.85; 0.10 0.55 0.20];      % as pf_cross_shelf_u
hl = gobjects(0); nm = {}; j = 0; q0 = [];
for m = 1:numel(Qk)
    q = Qk{m}; if isempty(q), continue; end
    if isempty(q0), q0 = q; end
    lw = S.lw_line;
    if strcmp(q.label, c.ref), cc = red; lw = S.lw_line + 0.6; else, j = j + 1; cc = oth(min(j, 2), :); end
    for i = 1:numel(xs)
        [~, ix] = min(abs(q.x / 1e3 - xs(i)));
        plot(ax, q.y / 1e3, q.U(ix, :), sty{i}, 'Color', cc, 'LineWidth', lw);
    end
    [~, s] = ps_value(q.r, sw.key);
    hl(end + 1) = plot(ax, NaN, NaN, '-', 'Color', cc, 'LineWidth', lw); nm{end + 1} = s; %#ok<AGROW>
end
end

function frame_(ax, c, S, q0, xlab, ylab, ttl)
yline(ax, 0, '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
xline(ax, q0.r.y0 / 1e3, ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
xlim(ax, [c.strip, q0.r.Ly / 1e3 - c.strip]);
xl = ''; if xlab, xl = 'y (km)'; end
yl = ''; if ylab, yl = '\int u dz (m^2 s^{-1})'; end
ps_axes(ax, S, 'xlabel', xl, 'ylabel', yl, 'title', ttl);
if ~xlab, ax.XTickLabel = {}; end
set(ax, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.12, 'Box', 'on');
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try
    q = ps_fields(c, label);
catch err
    fprintf('pf_cross_shelf_ensemble: %s skipped (%s)\n', label, err.message);
end
end
