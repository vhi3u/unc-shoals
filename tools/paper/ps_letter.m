function h = ps_letter(ax, S, k, varargin)
% h = ps_letter(ax, S, k, ...)   panel letter '(a)', '(b)', ... (k = 1, 2, ...) on the axes ax
%
%   'mode'    'box' (default): bold, in a white box with a black edge inside
%             the panel's corner; 'title': put in front of the panel's title
%             ('(b) Shoal Length'; the first line of a two-line title)
%   'corner'  for 'box': 'nw' (default), 'ne', 'sw', 'se'
% Returns the text object (the title for 'title').
ip = inputParser;
addParameter(ip, 'mode', 'box'); addParameter(ip, 'corner', 'nw');
parse(ip, varargin{:}); o = ip.Results;
s = sprintf('(%c)', 'a' + k - 1);
if strcmp(o.mode, 'title')
    h = ax.Title; t = h.String;
    if ischar(t) && size(t, 1) > 1, t = cellstr(t); end
    if iscell(t)
        if isempty(t) || isempty(t{1}), t{1} = s; else, t{1} = [s ' ' t{1}]; end
    elseif isempty(t)
        title(ax, s, 'FontSize', S.fs_title, 'FontWeight', 'bold'); return
    else
        t = [s ' ' t];
    end
    h.String = t;
    return
end
e = 0.03;                                                     % inset from the side edges, normalized
P = getpixelposition(ax); ey = e * P(3) / max(P(4), 1);       % the same inset in px from top or bottom
switch o.corner
    case 'nw', x = e;     y = 1 - ey; ha = 'left';  va = 'top';
    case 'ne', x = 1 - e; y = 1 - ey; ha = 'right'; va = 'top';
    case 'sw', x = e;     y = ey;     ha = 'left';  va = 'bottom';
    case 'se', x = 1 - e; y = ey;     ha = 'right'; va = 'bottom';
    otherwise, error('ps_letter: corner %s', o.corner);
end
h = text(ax, x, y, s, 'Units', 'normalized', 'HorizontalAlignment', ha, 'VerticalAlignment', va, ...
         'FontSize', S.fs_letter, 'FontWeight', 'bold', 'BackgroundColor', 'w', 'EdgeColor', 'k', ...
         'Margin', 2, 'Clipping', 'off', 'HandleVisibility', 'off');
end
