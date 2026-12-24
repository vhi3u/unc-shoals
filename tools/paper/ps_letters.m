function ax = ps_letters(f, S, varargin)
% ax = ps_letters(f, S, ...)   letter every panel of the figure f: (a), (b), ... (ps_letter)
%
% The visible axes of f (hidden helper axes, missing panels drawn 'axis off',
% colorbars and legends are left out), read left to right, top to bottom: rows
% by the top edge of each panel (a panel spanning two rows sits in the first),
% then by the left edge. Returns the axes in that order.
%   'mode'    'auto' (default): a line plot with a title gets the letter in
%             front of its title; a map or section (pcolor, surf, image), or a
%             panel with no title, a box in its corner. 'box' or 'title': all one way
%   'corner'  for the boxes (default 'nw')
ip = inputParser;
addParameter(ip, 'mode', 'auto'); addParameter(ip, 'corner', 'nw');
parse(ip, varargin{:}); o = ip.Results;
drawnow;
ax = findobj(f, 'Type', 'axes', 'Visible', 'on');
if isempty(ax), return; end
n = numel(ax); P = zeros(n, 4);
for k = 1:n, P(k, :) = getpixelposition(ax(k), true); end
top = P(:, 2) + P(:, 4); tol = 0.25 * min(P(:, 4));
[~, o1] = sort(-top); row = zeros(n, 1); r = 0; t0 = Inf;
for k = o1'
    if t0 - top(k) > tol, r = r + 1; t0 = top(k); end
    row(k) = r;
end
[~, ord] = sortrows([row, P(:, 1)]); ax = ax(ord);
for k = 1:n
    m = o.mode;
    if strcmp(m, 'auto')
        ismap = ~isempty(findobj(ax(k), 'Type', 'surface')) || ~isempty(findobj(ax(k), 'Type', 'image'));
        t = ax(k).Title.String; hast = ~isempty(t) && ~(iscell(t) && all(cellfun(@isempty, t)));
        if ~ismap && hast, m = 'title'; else, m = 'box'; end
    end
    ps_letter(ax(k), S, k, 'mode', m, 'corner', o.corner);
end
end
