function f = ps_sweep_maps(c, S, sw, F, TW, o)
% f = ps_sweep_maps(c, S, sw, F, TW, o)   the bathymetry-sweep map figure layout
%
% The layout of the earlier tools/vis_u_mean_sweeps.m (the old Fig. 3): one row
% per sweep in sw, three maps and a square line plot, compact tiles. Scaled from
% that figure (900 x 700 px at 14-pt ticks) by S.fs / 14, so the 18-pt fonts
% sit as the 14-pt ones did there.
%   maps    o.map(q) (nx x ny, NaN on land) for F{k, 1:3}; one colour scale,
%           o.cmap and o.clim; the colorbar inside the bottom-right corner of
%           each row's last map on a white backing (ps_cbback), units o.cbtitle
%           along the bar, three ticks (or o.cbticks / o.cbticklabels), a
%           x10^n exponent for small values; the gate x = x_line dashed.
%   line    o.prof(q) against y (km) for the row's runs (S.seq colours, PS_R
%           black) and the cape-only twin (S.cape, dashed); y-axis on the
%           right, labelled o.ylabel; o.logy for a log axis; legend below.
%           With o.side, a function [h, names] = o.side(ax, Frow, colours, S, key)
%           draws the panel instead (its own x and labels; legend below).
% F, TW: cells (numel(sw) x 3) of ps_fields structs, [] where missing.

nr = numel(sw); sc = S.fs / 14;
fw = round(900 * sc); fh = round(350 * nr * sc);
f = figure('Color', 'w', 'Position', [40 40 fw fh], 'Visible', 'off');
tl = tiledlayout(f, nr, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
maps = gobjects(nr, 3); ph = gobjects(nr, 1);
for k = 1:nr
    for m = 1:3
        ax = nexttile(tl, (k - 1) * 4 + m); maps(k, m) = ax;
        q = F{k, m};
        if isempty(q)
            axis(ax, 'off');
            text(ax, 0.5, 0.5, [sw(k).labels{m} ': missing'], 'Units', 'normalized', 'HorizontalAlignment', 'center');
            continue;
        end
        [~, s] = ps_value(q.r, sw(k).key);
        ps_map(ax, q, o.map(q), S, 'cmap', o.cmap, 'clim', o.clim, 'x_line', q.r.x_line / 1e3, ...
               'ylabels', m == 1, 'xlabels', k == nr, 'title', s, 'strip', c.strip, 'equal', false);
    end
    % placeholder: reserves the line plot's tile (the real axes go in after layout)
    ph(k) = nexttile(tl, (k - 1) * 4 + 4);
    set(ph(k), 'Visible', 'off');
end
drawnow;

% colorbar: one per row, inside the bottom-right corner of the last map (the
% map keeps its size: its position is put back after the colorbar is added)
for k = 1:nr
    for m = 3
        if ~isgraphics(maps(k, m)) || strcmp(maps(k, m).Visible, 'off'), continue; end
        P = maps(k, m).Position; cb = colorbar(maps(k, m)); maps(k, m).Position = P;
        cw = 0.018 * 1350 / fw * sc; ch = P(4) * 0.28;
        cb.Position = [P(1) + P(3) - cw - 0.02 * P(3) - 0.004, P(2) + 0.03 * P(4), cw, ch];
        cb.YAxisLocation = 'left'; cb.FontSize = S.fs_small;
        cb.Label.String = o.cbtitle; cb.Label.FontSize = S.fs_small;
        if isfield(o, 'cbticks') && ~isempty(o.cbticks)
            cb.Ticks = o.cbticks;
            if isfield(o, 'cbticklabels'), cb.TickLabels = o.cbticklabels; end
        else
            cb.Ticks = three_ticks_(o.clim);
        end
        mx = max(abs(o.clim));
        if ~(isfield(o, 'cbticklabels') && ~isempty(o.cbticklabels)) && mx > 0 && mx < 0.01
            cb.Ruler.Exponent = floor(log10(mx));       % x10^n above the bar
        end
    end
end
drawnow;
for k = 1:nr
    if isgraphics(maps(k, 3)) && ~strcmp(maps(k, 3).Visible, 'off')
        cbk = findobj(f, 'Type', 'ColorBar'); cbk = cbk(arrayfun(@(b) isequal(b.Axes, maps(k, 3)), cbk));
        if ~isempty(cbk), ps_cbback(maps(k, 3), cbk(1), S); end
    end
end

% line plots: square, top level with the maps, y-axis on the right, legend below
for k = 1:nr
    T = maps(k, 3).Position; P = ph(k).Position;
    lab = 3.2 * S.fs * sc;                                     % room for the right tick labels and y-label, px
    side = min(P(3) * fw - lab, T(4) * fh * 0.72);
    ax = axes(f, 'Position', [P(1) + (P(3) * fw - lab - side) / 2 / fw, T(2) + T(4) - side / fh, side / fw, side / fh]);
    hold(ax, 'on');
    col = S.seq(3); hl = gobjects(0); nm = {};
    if isfield(o, 'side')
        [hl, nm] = o.side(ax, F(k, :), col, S, sw(k).key);
        ps_axes(ax, S, 'xlabel', o.side_xlabel, 'ylabel', o.ylabel, 'title', o.title);
        set(ax, 'YAxisLocation', 'right', 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.12);
        lg = legend(ax, hl, nm, 'Location', 'none', 'FontSize', S.fs_small, 'Box', 'off');
        lg.Units = 'normalized'; A = ax.Position; L = lg.Position;
        lg.Position = [A(1) + A(3) / 2 - L(3) / 2, A(2) - 0.085 * sc * 700 / fh - L(4), L(3), L(4)];
        continue
    end
    for m = 1:3
        q = F{k, m}; if isempty(q), continue; end
        cc = col(m, :); lw = S.lw_line; if strcmp(q.label, c.ref), cc = S.ref; lw = S.lw_line + 0.6; end
        [~, s] = ps_value(q.r, sw(k).key);
        hl(end + 1) = plot(ax, q.y / 1e3, o.prof(q), '-', 'Color', cc, 'LineWidth', lw); nm{end + 1} = s; %#ok<AGROW>
    end
    it = find(~cellfun(@isempty, TW(k, :)), 1);        % none: no cape-only twin in this sweep
    if ~isempty(it)
        t = TW{k, it};
        hl(end + 1) = plot(ax, t.y / 1e3, o.prof(t), '--', 'Color', S.cape, 'LineWidth', S.lw_line); nm{end + 1} = 'Cape only';
    end
    if isfield(o, 'logy') && o.logy, set(ax, 'YScale', 'log'); else, yline(ax, 0, '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off'); end
    q = F{k, find(~cellfun(@isempty, F(k, :)), 1)};
    xline(ax, q.r.y0 / 1e3, ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
    xlim(ax, [c.strip, q.r.Ly / 1e3 - c.strip]);
    ps_axes(ax, S, 'xlabel', 'y (km)', 'ylabel', o.ylabel, 'title', o.title);
    set(ax, 'YAxisLocation', 'right', 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.12);
    lg = legend(ax, hl, nm, 'Location', 'none', 'FontSize', S.fs_small, 'Box', 'off');
    lg.Units = 'normalized'; A = ax.Position; L = lg.Position;
    lg.Position = [A(1) + A(3) / 2 - L(3) / 2, A(2) - 0.085 * sc * 700 / fh - L(4), L(3), L(4)];
end
end

function t = three_ticks_(cl)
d = diff(cl); e = 10 ^ floor(log10(d / 2)); r = @(v) round(v / e) * e;
t = unique([r(cl(1) + 0.02 * d), r(mean(cl)), r(cl(2) - 0.02 * d)]);
t = t(t >= cl(1) & t <= cl(2));
end
