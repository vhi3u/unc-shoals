function [ax, hp] = ps_map(ax, F, A, S, varargin)
% [ax, hp] = ps_map(ax, F, A, S, ...)   one plan-view map panel of a run
%
% A: nx x ny on F's grid (x <= Xmax), NaN on land. Drawn between the strips
% (y = strip .. Ly - strip), x 0 .. Xmax, equal axes, land gray, with
% isobaths of the wet depth F.h.
% Options:
%   'cmap', 'clim'      colours
%   'isobaths'          depths, m (default [5 10 20 30 40]); [] for none
%   'shoal_iso'         true: in place of 'isobaths', the shoal's isobaths every
%                       5 m (S.iso_shoal; only where the shoal raises the bottom
%                       above the run's row farthest from y0, so not along the
%                       coast) and one thick black isobath through the gate
%                       x = r.x_line (its depth there rounded to 5 m), each
%                       labelled with its depth
%   'x_line'            dashed gate at this x (km); [] for none
%   'ylabels'           true: y tick labels and label (first column)
%   'xlabels'           true: x tick labels and label (bottom row)
%   'title', 'letter'   as ps_axes
%   'equal'             true (default): equal axes; false: the panel fills its
%                       tile (the sweep map figures size the figure instead)
ip = inputParser;
addParameter(ip, 'cmap', S.balance); addParameter(ip, 'clim', []);
addParameter(ip, 'isobaths', [5 10 20 30 40]); addParameter(ip, 'x_line', []);
addParameter(ip, 'shoal_iso', false);
addParameter(ip, 'ylabels', true); addParameter(ip, 'xlabels', true);
addParameter(ip, 'title', ''); addParameter(ip, 'letter', '');
addParameter(ip, 'strip', 20); addParameter(ip, 'equal', true);
parse(ip, varargin{:}); o = ip.Results;
x = F.x / 1e3; y = F.y / 1e3;
iy = y >= o.strip & y <= max(y) - o.strip + 0.5 * (y(2) - y(1));
hold(ax, 'on');
hp = pcolor(ax, x, y(iy), A(:, iy)');
set(hp, 'EdgeColor', 'none');
set(ax, 'Color', S.land);
colormap(ax, o.cmap);
if ~isempty(o.clim), clim(ax, o.clim); end
if o.shoal_iso
    H = F.h(:, iy)'; H(H <= 0) = NaN;
    [~, jf] = max(abs(y(iy) - F.r.y0 / 1e3)); ref = H(jf, :);         % the bare shelf: the row farthest from the shoal
    Hs = H; Hs(~(H < ref - 0.5)) = NaN;                                % the shoal alone
    [~, hc] = contour(ax, x, y(iy), Hs, lv_(S.iso_shoal), 'Color', S.iso_shoal_col, 'LineWidth', S.lw_iso_shoal); lab_(hc, S);
    [~, ig] = min(abs(x - F.r.x_line / 1e3)); hb = round(ref(ig) / 5) * 5;
    if isfinite(hb), [~, hc] = contour(ax, x, y(iy), H, [hb hb], 'Color', 'k', 'LineWidth', S.lw_iso_break); lab_(hc, S); end
elseif ~isempty(o.isobaths)
    H = F.h(:, iy)'; H(H <= 0) = NaN;
    [~, hc] = contour(ax, x, y(iy), H, o.isobaths, 'Color', S.iso, 'LineWidth', 0.6);
    hc.HandleVisibility = 'off';
end
if ~isempty(o.x_line), xline(ax, o.x_line, '--', 'Color', S.gate, 'LineWidth', 1.2); end
if o.equal, axis(ax, 'equal'); end
xlim(ax, [0 max(x)]); ylim(ax, [min(y(iy)) max(y(iy))]);
xl = ''; yl = '';
if o.xlabels, xl = 'x (km)'; else, set(ax, 'XTickLabel', []); end
if o.ylabels, yl = 'y (km)'; else, set(ax, 'YTickLabel', []); end
ps_axes(ax, S, 'xlabel', xl, 'ylabel', yl, 'title', o.title, 'letter', o.letter);
end

function lab_(hc, S)
% a contour's depth labels, one per line, '<d> m'
if isempty(hc) || ~isgraphics(hc), return; end
set(hc, 'HandleVisibility', 'off', 'ShowText', 'on', 'LabelFormat', '%g m', 'LabelSpacing', 2000);
try, hc.LabelFontSize = S.fs_clabel; catch, end
end

function v = lv_(v)
% contour levels: one level written twice (a scalar would be a count)
if isscalar(v), v = [v v]; end
end
