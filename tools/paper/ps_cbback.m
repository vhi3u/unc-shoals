function ps_cbback(ax, cb, ~)
% ps_cbback(ax, cb, S)   a white backing in the axes ax behind a colorbar placed inside it
%
% For a vertical colorbar cb sitting inside the axes ax: a white, slightly
% transparent box behind the bar, its tick labels and its label (on the side
% cb.YAxisLocation says), so they stay readable over a dark field. Drawn in
% ax, so it sits over the map and under the colorbar. The tick label width
% is estimated from the longest label at cb.FontSize. Call it after the
% colorbar has its final position and ticks.

f = ancestor(ax, 'figure'); u = f.Units; f.Units = 'pixels'; F = f.Position; f.Units = u;
P = cb.Position; A = ax.Position;
px = 1.1;                                                            % points to pixels, about
tl = cellfun(@(s) regexprep(s, '[\\{}^_]|\\times', ''), cellstr(cb.TickLabels), 'UniformOutput', false);
nch = max([cellfun(@numel, tl); 1]);
wt = (0.56 * nch + 0.5) * cb.FontSize * px / F(3);                   % ticks and their gap
wl = 0; if ~isempty(cb.Label.String), wl = 1.35 * cb.Label.FontSize * px / F(3); end
ph = 8 / F(3); pv = 0.7 * cb.FontSize * px / F(4);
if strcmp(cb.YAxisLocation, 'left'), x = [P(1) - wt - wl - ph, P(1) + P(3) + ph];
else, x = [P(1) - ph, P(1) + P(3) + wt + wl + ph]; end
y = [P(2) - pv, P(2) + P(4) + pv];
xl = xlim(ax); yl = ylim(ax);
X = xl(1) + (x - A(1)) / A(3) * diff(xl); X = min(max(X, xl(1)), xl(2));
Y = yl(1) + (y - A(2)) / A(4) * diff(yl); Y = min(max(Y, yl(1)), yl(2));
if strcmp(ax.YDir, 'reverse'), Y = yl(2) - (Y - yl(1)); end
hold(ax, 'on');
patch(ax, X([1 2 2 1]), Y([1 1 2 2]), 'w', 'FaceAlpha', 0.82, 'EdgeColor', [0.6 0.6 0.6], ...
      'LineWidth', 0.5, 'HandleVisibility', 'off', 'Clipping', 'on');
end
