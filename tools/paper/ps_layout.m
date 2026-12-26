function [f, pos, L] = ps_layout(cols, rows, varargin)
% [f, pos, L] = ps_layout(cols, rows, ...)   a figure of fixed-size panels, in pixels
%
% Every paper figure with map or x-z panels draws them at the size they have
% in pf_reference_still (vishoals' layout at the paper fonts), so the panels
% match from figure to figure:
%   L.map_w x L.map_h   plan-view map (x 0-90 km, y between the strips)
%   L.map_w x L.xz_h    x-z section
% The figure is sized to hold the panels, the gaps and the margins exactly,
% and is ps_style's S.fig_w (1000) px wide: the panels (cols and rows alike, so
% their shapes stay) are scaled by L.s to fill what the gaps and margins leave
% ('fit', false: as given). Every paper figure is placed at the full text
% width, so one width gives one text size in all of them.
%   cols     panel column widths, px, left to right
%   rows     panel row heights, px, top to bottom
%   'gx'     gap after each column but the last, px (scalar or vector; default L.gx)
%   'gy'     gap after each row but the last, px (scalar or vector; default L.gy)
%   'margin' [left bottom right top], px (default [L.left L.bottom 20 L.top])
%   'fit'    true (default): scale the panels to the width S.fig_w
% pos(r, c) is the normalized Position of panel (r, c); pos(r, c, nr, nc)
% spans nr rows and nc columns. px(x, y, w, h) converts a box in pixels from
% the figure's bottom-left corner (L.px). L.x(c), L.y(r): a panel's left and
% bottom edges in px; L.fw, L.fh the figure size.

L.map_w = 247; L.map_h = 577; L.xz_h = 271;     % pf_reference_still's panels, px
L.gx = 24; L.gy = 34;                            % its column gap; its gap under a map with no x labels
L.left = 73; L.bottom = 59; L.top = 36;          % room for y labels, x labels, one-line titles
L.cb_w = 20; L.cb_gap = 8;                       % an outside colorbar: width, gap to its panel
L.cb_room = 110;                                 % the bar, its tick labels and its label, px
ip = inputParser;
addParameter(ip, 'gx', L.gx); addParameter(ip, 'gy', L.gy);
addParameter(ip, 'margin', [L.left L.bottom 20 L.top]); addParameter(ip, 'fit', true);
parse(ip, varargin{:}); o = ip.Results;
nc = numel(cols); nr = numel(rows);
gx = o.gx(:)'; if isscalar(gx), gx = repmat(gx, 1, max(nc - 1, 0)); end
gy = o.gy(:)'; if isscalar(gy), gy = repmat(gy, 1, max(nr - 1, 0)); end
m = o.margin;
L.s = 1;
if o.fit && nargin > 0 && ~(isequal(cols, 1) && isequal(rows, 1))   % ps_layout(1, 1): the constants alone
    W = ps_style().fig_w; L.s = (W - m(1) - sum(gx) - m(3)) / sum(cols);
    cols = cols * L.s; rows = rows * L.s;
end
L.fw = round(m(1) + sum(cols) + sum(gx) + m(3));
L.fh = round(m(2) + sum(rows) + sum(gy) + m(4));
L.x = m(1) + [0, cumsum(cols(1:end - 1) + gx)];                   % left edges, px
top = L.fh - m(4) - [0, cumsum(rows(1:end - 1) + gy)];             % top edges, px
L.y = top - rows;                                                   % bottom edges, px
L.cols = cols; L.rows = rows;
f = figure('Color', 'w', 'Units', 'pixels', 'Position', [40 40 L.fw L.fh], 'Visible', 'off');
L.px = @(x, y, w, h) [x / L.fw, y / L.fh, w / L.fw, h / L.fh];
pos = @(r, c, varargin) span_(L, r, c, varargin{:});
end

function P = span_(L, r, c, nr, nc)
if nargin < 4, nr = 1; end
if nargin < 5, nc = 1; end
x0 = L.x(c); x1 = L.x(c + nc - 1) + L.cols(c + nc - 1);
y1 = L.y(r) + L.rows(r); y0 = L.y(r + nr - 1);
P = L.px(x0, y0, x1 - x0, y1 - y0);
end
