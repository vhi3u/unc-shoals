function f = ps_sweep_maps(c, S, sw, F, TW, o)
% f = ps_sweep_maps(c, S, sw, F, TW, o)   the bathymetry-sweep map figure layout
%
% The layout of the earlier tools/vis_u_mean_sweeps.m (the old Fig. 3): one row
% per sweep in sw, three maps and a square line plot. Fixed panels
% (ps_layout): each map the size of pf_reference_still's.
%   maps    o.map(q) (nx x ny, NaN on land) for F{k, 1:3}; one colour scale,
%           o.cmap and o.clim; the colorbar inside the bottom-right corner of
%           each row's last map, units o.cbtitle above it (o.cb_out: just right
%           of the map, its full height, units o.cbtitle along the bar), three ticks (or o.cbticks / o.cbticklabels), a
%           x10^n exponent for small values; the gate x = x_line dashed.
%           o.shoal_iso: ps_map's few thick isobaths (every 5 m to 25 m, dark
%           green) and the gate thick dashed.
%           o.xmarks(q) (km) with o.xmcol (rows): thick dashed coloured lines at
%           those x in place of the gate; o.tcol (rows): the line plots' title colours
%           (upper, lower), to tie each plot to its line on the maps.
%   line    o.prof(q) against y (km) for the row's runs (S.seq colours, PS_R
%           black) and the cape-only twin (S.cape, dashed); y-axis on the
%           right, labelled o.ylabel; o.logy for a log axis; legend below.
%           With o.side, a function [h, names] = o.side(ax, Frow, colours, S, key)
%           draws the panel instead (its own x and labels; legend below).
%           o.prof2, o.ylabel2 (o.title2): a second plot of the same kind under the first,
%           its bottom level with the maps (x labels only on the last row's
%           lower plot, as the maps).
%           o.lcol (rows: the colours of the runs other than PS_R, in order),
%           o.lcol_ref (PS_R's); o.leg_in: the legend inside the plot instead of
%           below: top right of the lower plot with o.prof2, else 'best' in the one plot.
%           o.maps_only: no line plots (o.prof not needed); o.after(ax, q):
%           more drawing on each map (e.g. a contour).
% F, TW: cells (numel(sw) x 3) of ps_fields structs, [] where missing.

nr = numel(sw);
cbout = isfield(o, 'cb_out') && o.cb_out;
% fixed panels (ps_layout): maps the size of pf_reference_still's, a square
% line plot after them; the outside colorbar (o.cb_out) sits in the gap
[~, ~, L0] = ps_layout(1, 1); close(gcf);
side = 250;                                                    % the line plot, px
g3 = 40; if cbout, g3 = L0.cb_gap + L0.cb_w + 92; end          % room for the bar's ticks and label
mo = isfield(o, 'maps_only') && o.maps_only;                  % no line plots: the maps and their colorbars
if mo
    [f, pos, L] = ps_layout([L0.map_w L0.map_w L0.map_w], repmat(L0.map_h, 1, nr), ...
                            'gx', [L0.gx L0.gx], 'gy', 48, 'margin', [L0.left L0.bottom g3 L0.top]);
else
    [f, pos, L] = ps_layout([L0.map_w L0.map_w L0.map_w side], repmat(L0.map_h, 1, nr), ...
                            'gx', [L0.gx L0.gx g3], 'gy', 48, 'margin', [L0.left L0.bottom 112 L0.top]);
    side = L.cols(4);                                          % the line plot, scaled with the panels
end
maps = gobjects(nr, 3);
for k = 1:nr
    for m = 1:3
        ax = axes(f, 'Position', pos(k, m)); maps(k, m) = ax;
        q = F{k, m};
        if isempty(q)
            axis(ax, 'off');
            text(ax, 0.5, 0.5, [sw(k).labels{m} ': missing'], 'Units', 'normalized', 'HorizontalAlignment', 'center', 'Interpreter', 'none');
            continue;
        end
        [~, s] = ps_value(q.r, sw(k).key);
        xm = isfield(o, 'xmarks'); iso = {};
        si = isfield(o, 'shoal_iso') && o.shoal_iso; if si, iso = {'shoal_iso', true}; end
        ps_map(ax, q, o.map(q), S, 'cmap', o.cmap, 'clim', o.clim, 'x_line', ternary_(xm, [], q.r.x_line / 1e3), ...
               'ylabels', m == 1, 'xlabels', k == nr, 'title', s, 'strip', c.strip, 'equal', false, iso{:});
        if isfield(o, 'after'), hold(ax, 'on'); o.after(ax, q); end   % extra drawing on the map
        if xm
            xs = o.xmarks(q);
            for i = 1:numel(xs), xline(ax, xs(i), '--', 'Color', o.xmcol(i, :), 'LineWidth', S.lw_transect, 'HandleVisibility', 'off'); end
        end
        ax.Position = pos(k, m);
    end
end

% colorbar: one per row on its last map; o.cb_out: just right of it, the
% map's full height; else inside its bottom-right corner, units above the bar
for k = 1:nr
    ax = maps(k, 3);
    if ~isgraphics(ax) || strcmp(ax.Visible, 'off'), continue; end
    if cbout
        cb = ps_cbar(ax, L, S, o.cbtitle, 'exp', false);
    else
        P0 = ax.Position; cb = colorbar(ax); ax.Position = P0;
        A = P0 .* [L.fw L.fh L.fw L.fh]; cw = 25; ch = 0.3 * A(4);
        cb.Position = L.px(A(1) + A(3) - cw - 0.05 * A(3), A(2) + 0.04 * A(4), cw, ch);
        ax.Position = P0;
        cb.YAxisLocation = 'left'; cb.FontSize = S.fs_small;
        cb.Title.String = o.cbtitle; cb.Title.FontSize = S.fs_small; cb.Title.FontWeight = 'normal';
        cb.Title.HorizontalAlignment = 'right';
    end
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

% line plots: square, top level with the maps, y-axis on the right, legend below
if mo, return; end
for k = 1:nr
    P = pos(k, 4) .* [L.fw L.fh L.fw L.fh];
    ax = axes(f, 'Position', L.px(P(1), P(2) + P(4) - side, side, side));
    hold(ax, 'on');
    if isfield(o, 'side')
        col = S.seq(3);
        [hl, nm] = o.side(ax, F(k, :), col, S, sw(k).key);
        ps_axes(ax, S, 'xlabel', o.side_xlabel, 'ylabel', o.ylabel, 'title', o.title);
        set(ax, 'YAxisLocation', 'right', 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.12);
        lg = legend(ax, hl, nm, 'Location', 'none', 'FontSize', S.fs_small, 'Box', 'off');
        lg.Units = 'normalized'; A = ax.Position; G = lg.Position;
        lg.Position = [A(1) + A(3) / 2 - G(3) / 2, A(2) - 110 / L.fh - G(4), G(3), G(4)];
        continue
    end
    two = isfield(o, 'prof2');
    [hl, nm] = lines_(ax, c, S, sw(k), F(k, :), TW(k, :), o, o.prof, o.ylabel, o.title, ~two);
    if isfield(o, 'tcol'), ax.Title.Color = o.tcol(1, :); end
    if two                                             % the second plot under the first, bottom level with the maps
        ax2 = axes(f, 'Position', L.px(P(1), P(2), side, side)); hold(ax2, 'on');
        t2 = ''; if isfield(o, 'title2'), t2 = o.title2; end
        [hl2, nm2] = lines_(ax2, c, S, sw(k), F(k, :), TW(k, :), o, o.prof2, o.ylabel2, t2, k == nr);   % x labels on the last row only, as the maps
        if isfield(o, 'tcol'), ax2.Title.Color = o.tcol(min(2, end), :); end
    end
    if isfield(o, 'leg_in') && o.leg_in && two     % top right of the lower plot, clear of the curves (they lie near 0 offshore)
        lg = legend(ax2, hl2, nm2, 'Location', 'northeast', 'FontSize', S.fs - 4, 'Box', 'off');
        lg.ItemTokenSize = [18 18];
    elseif isfield(o, 'leg_in') && o.leg_in
        legend(ax, hl, nm, 'Location', 'best', 'FontSize', S.fs_small, 'Box', 'off');   % where it covers the least data
    else
        lg = legend(ax, hl, nm, 'Location', 'none', 'FontSize', S.fs_small, 'Box', 'off');
        lg.Units = 'normalized'; A = ax.Position; if two, A = ax2.Position; end
        G = lg.Position; lg.Position = [A(1) + A(3) / 2 - G(3) / 2, A(2) - 110 / L.fh - G(4), G(3), G(4)];
    end
end
end

function [hl, nm] = lines_(ax, c, S, sw, Frow, TWrow, o, prof, ylab, ttl, xlab)
% one line plot: prof(q) against y for the row's runs and the cape-only twin
col = S.seq(3); hl = gobjects(0); nm = {}; j = 0;
for m = 1:3
    q = Frow{m}; if isempty(q), continue; end
    lw = S.lw_line;
    if strcmp(q.label, c.ref)
        cc = S.ref; lw = S.lw_line + 0.6; if isfield(o, 'lcol_ref'), cc = o.lcol_ref; end
    elseif isfield(o, 'lcol')
        j = j + 1; cc = o.lcol(min(j, size(o.lcol, 1)), :);
    else
        cc = col(m, :);
    end
    [~, s] = ps_value(q.r, sw.key);
    hl(end + 1) = plot(ax, q.y / 1e3, prof(q), '-', 'Color', cc, 'LineWidth', lw); nm{end + 1} = s; %#ok<AGROW>
end
it = find(~cellfun(@isempty, TWrow), 1);           % none: no cape-only twin in this sweep
if ~isempty(it)
    t = TWrow{it};
    hl(end + 1) = plot(ax, t.y / 1e3, prof(t), '--', 'Color', S.cape, 'LineWidth', S.lw_line); nm{end + 1} = 'Cape only';
end
if isfield(o, 'logy') && o.logy, set(ax, 'YScale', 'log'); else, yline(ax, 0, '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off'); end
q = Frow{find(~cellfun(@isempty, Frow), 1)};
xline(ax, q.r.y0 / 1e3, ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
xlim(ax, [c.strip, q.r.Ly / 1e3 - c.strip]);
if xlab, xl = 'y (km)'; else, xl = ''; end
ps_axes(ax, S, 'xlabel', xl, 'ylabel', ylab, 'title', ttl);
if ~xlab, ax.XTickLabel = {}; end
set(ax, 'YAxisLocation', 'right', 'XGrid', 'on', 'YGrid', 'on', 'GridAlpha', 0.12);
end

function t = three_ticks_(cl)
d = diff(cl); e = 10 ^ floor(log10(d / 2)); r = @(v) round(v / e) * e;
t = unique([r(cl(1) + 0.02 * d), r(mean(cl)), r(cl(2) - 0.02 * d)]);
t = t(t >= cl(1) & t <= cl(2));
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
