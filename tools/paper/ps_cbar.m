function cb = ps_cbar(ax, L, S, label, varargin)
% cb = ps_cbar(ax, L, S, label, ...)   a colorbar just right of a panel, its full height
%
% For figures laid out with ps_layout (L): the bar is L.cb_w px wide, L.cb_gap
% px right of ax, as tall as ax ('frac' < 1: that fraction, centred); ticks
% and label on its right, at S.fs. The panel keeps its size. An exponent
% (x10^n) for small limits ('exp', true by default). 'to', another axes: the
% bar goes beside that one instead (coloured as ax).
ip = inputParser;
addParameter(ip, 'frac', 1); addParameter(ip, 'exp', true); addParameter(ip, 'to', []);
parse(ip, varargin{:}); o = ip.Results;
P0 = ax.Position;
cb = colorbar(ax); ax.Position = P0;
to = o.to; if isempty(to), to = ax; end
P = to.Position .* [L.fw L.fh L.fw L.fh];
h = P(4) * o.frac;
cb.Position = L.px(P(1) + P(3) + L.cb_gap, P(2) + (P(4) - h) / 2, L.cb_w, h);
ax.Position = P0;
cb.YAxisLocation = 'right'; cb.FontSize = S.fs;
cb.Label.String = label; cb.Label.FontSize = S.fs;
cl = clim(ax); mx = max(abs(cl));
if o.exp && mx > 0 && mx < 0.01, cb.Ruler.Exponent = floor(log10(mx)); end
end
