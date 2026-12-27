function [ax, hp] = ps_map(ax, F, A, S, varargin)
% [ax, hp] = ps_map(ax, F, A, S, ...)   one plan-view map panel of a run
%
% A: nx x ny on F's grid (x <= Xmax), NaN on land. Drawn between the strips
% (y = strip .. Ly - strip), x 0 .. Xmax, equal axes, land gray, with
% isobaths of the wet depth F.h.
% Options:
%   'cmap', 'clim'      colours
%   'isobaths'          depths, m (default [5 10 20 30 40]); [] for none
%   'shoal_iso'         true: in place of 'isobaths', isobaths every 5 m to 25 m
%                       (S.iso_shoal) over the whole map, black at 0.8 opacity, unlabelled;
%                       the gate (x_line) thick dashed (S.lw_transect)
%   'x_line'            dashed gate at this x (km); [] for none
%   'lw_gate'           its line width (default S.lw_transect with shoal_iso, else 1.2)
%   'ylabels'           true: y tick labels and label (first column)
%   'xlabels'           true: x tick labels and label (bottom row)
%   'title', 'letter'   as ps_axes
%   'equal'             true (default): equal axes; false: the panel fills its
%                       tile (the sweep map figures size the figure instead)
ip = inputParser;
addParameter(ip, 'cmap', S.balance); addParameter(ip, 'clim', []);
addParameter(ip, 'isobaths', [5 10 20 30 40]); addParameter(ip, 'x_line', []);
addParameter(ip, 'shoal_iso', false); addParameter(ip, 'lw_gate', []);
addParameter(ip, 'ylabels', true); addParameter(ip, 'xlabels', true);
addParameter(ip, 'title', ''); addParameter(ip, 'letter', '');
addParameter(ip, 'strip', 20); addParameter(ip, 'equal', true);
parse(ip, varargin{:}); o = ip.Results;
x = F.x / 1e3; y = F.y / 1e3;
iy = y >= o.strip & y <= max(y) - o.strip + 0.5 * (y(2) - y(1));
hold(ax, 'on');
hp = pcolor(ax, x, y(iy), A(:, iy)');
set(hp, 'EdgeColor', 'none', 'FaceColor', 'interp');
set(ax, 'Color', S.land);
colormap(ax, o.cmap);
if ~isempty(o.clim), clim(ax, o.clim); end
if o.shoal_iso
    H = F.h(:, iy)'; H(H <= 0) = NaN;
    [~, hc] = contour(ax, x, y(iy), H, lv_(S.iso_shoal), 'Color', S.iso_col, 'LineWidth', S.lw_iso_shoal); hc.EdgeAlpha = S.iso_alpha; hc.HandleVisibility = 'off';
elseif ~isempty(o.isobaths)
    H = F.h(:, iy)'; H(H <= 0) = NaN;
    [~, hc] = contour(ax, x, y(iy), H, o.isobaths, 'Color', S.iso, 'LineWidth', 0.6);
    hc.HandleVisibility = 'off';
end
if ~isempty(o.x_line), xline(ax, o.x_line, '--', 'Color', S.gate, 'LineWidth', ternary_(isempty(o.lw_gate), ternary_(o.shoal_iso, S.lw_transect, 1.2), o.lw_gate)); end
if o.equal, axis(ax, 'equal'); end
xlim(ax, [0 max(x)]); ylim(ax, [min(y(iy)) max(y(iy))]);
xl = ''; yl = '';
if o.xlabels, xl = 'x (km)'; else, set(ax, 'XTickLabel', []); end
if o.ylabels, yl = 'y (km)'; else, set(ax, 'YTickLabel', []); end
ps_axes(ax, S, 'xlabel', xl, 'ylabel', yl, 'title', o.title, 'letter', o.letter);
end

function v = lv_(v)
% contour levels: one level written twice (a scalar would be a count)
if isscalar(v), v = [v v]; end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
