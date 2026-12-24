function pf_cross_shelf_ensemble(varargin)
% pf_cross_shelf_ensemble(...)   paper figure: cross-shelf transport against y, several x at once
%
% pf_cross_shelf_u's line plots in ensemble style: for the shoal-depth (Z_S)
% and shoal-length (L_S) sweeps, one square panel each, the depth-integrated
% cross-shelf transport U = int u dz (m^2/s, > 0 offshore, time mean over
% c.span) against y at several x ('xs', default 40, 50, 60 km) overlaid. Colour:
% the run, as pf_cross_shelf_u (PS_R red, the others green and blue); shade:
% the x, light (inshore) to full (offshore). Legend top right: the runs, then
% the x in gray shades. The shoal centre y0 dotted.
% Options: as ps_config, and 'xs' (km). Writes pf_cross_shelf_ensemble.png.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'xs', [40 50 60]); parse(ip, varargin{:}); xs = ip.Results.xs(:)';
c = ps_config(varargin{:}); S = ps_style();
sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls'}));
red = [0.80 0.06 0.06]; oth = [0.06 0.25 0.85; 0.10 0.55 0.20];      % as pf_cross_shelf_u
fade = linspace(0.6, 0, numel(xs));                                % mix with white: inshore lightest
shade = @(cc, k) cc + (1 - cc) * fade(k);

side = 520;
[f, pos] = ps_layout(side * ones(1, numel(sw)), side, 'gx', 150, 'margin', [130 100 40 60]);
for k = 1:numel(sw)
    ax = axes(f, 'Position', pos(1, k)); hold(ax, 'on');
    hl = gobjects(0); nm = {}; j = 0; q0 = [];
    for m = 1:numel(sw(k).labels)
        q = try_(c, sw(k).labels{m}); if isempty(q), continue; end
        if isempty(q0), q0 = q; end
        lw = S.lw_line;
        if strcmp(q.label, c.ref), cc = red; lw = S.lw_line + 0.6; else, j = j + 1; cc = oth(min(j, 2), :); end
        for i = 1:numel(xs)
            [~, ix] = min(abs(q.x / 1e3 - xs(i)));
            h = plot(ax, q.y / 1e3, q.U(ix, :), '-', 'Color', shade(cc, i), 'LineWidth', lw);
            if i == numel(xs), [~, s] = ps_value(q.r, sw(k).key); hl(end + 1) = h; nm{end + 1} = s; end %#ok<AGROW>
        end
    end
    if isempty(q0), axis(ax, 'off'); continue; end
    for i = 1:numel(xs)                                            % the x key, in gray shades
        hl(end + 1) = plot(ax, NaN, NaN, '-', 'Color', shade([0 0 0], i), 'LineWidth', S.lw_line); %#ok<AGROW>
        nm{end + 1} = sprintf('x = %g km', xs(i)); %#ok<AGROW>
    end
    yline(ax, 0, '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
    xline(ax, q0.r.y0 / 1e3, ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
    xlim(ax, [c.strip, q0.r.Ly / 1e3 - c.strip]);
    yl = ''; if k == 1, yl = '\int u dz (m^2 s^{-1})'; end
    ps_axes(ax, S, 'xlabel', 'y (km)', 'ylabel', yl, 'title', [upper(sw(k).name(1)) sw(k).name(2:end)]);
    set(ax, 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.12, 'Box', 'on');
    legend(ax, hl, nm, 'Location', 'northeast', 'FontSize', S.fs_small, 'Box', 'off');
    ax.Position = pos(1, k);
end
ps_save(f, c, 'pf_cross_shelf_ensemble', S);
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_cross_shelf_ensemble: %s skipped (%s)\n', label, err.message); end
end
