function ps_scatter(ax, T, xt, ym, S, c, xl, yl, ttl, varargin)
% ps_scatter(ax, T, x, y, S, c, xlabel, ylabel, title, ...)   one point per run of a ps_theory table
%
% Shoal runs coloured by sweep (S.sweep_col, one marker per sweep), PS_R a black
% star, cape-only twins open gray circles. Options:
%   'legend'  true/false (false)
%   'log'     log-log axes (false); non-positive points are dropped
%   'oneone'  draw the 1:1 line and square equal limits (true)
ip = inputParser;
addParameter(ip, 'legend', false); addParameter(ip, 'log', false); addParameter(ip, 'oneone', true);
parse(ip, varargin{:}); o = ip.Results;
xt = xt(:); ym = ym(:);
if o.log, bad = ~(xt > 0 & ym > 0); xt(bad) = NaN; ym(bad) = NaN; end
hold(ax, 'on');
mk = struct('Zs', 'o', 'Ls', 'd', 'v0', 's', 'z0', '^', 'tau', 'v', 'Zsh', 'p');
names = struct(); for s = c.sweeps, names.(s.key) = s.name; end
hl = gobjects(0); nm = {};
for key = fieldnames(mk)'
    sel = strcmp(T.sweep, key{1}) & ~T.cape_only & ~strcmp(T.run, c.ref);
    if ~any(sel), continue; end
    cc = S.sweep_col.(key{1});
    hl(end + 1) = plot(ax, xt(sel), ym(sel), mk.(key{1}), 'Color', cc, 'MarkerFaceColor', cc, 'MarkerSize', S.ms + 2); %#ok<AGROW>
    nm{end + 1} = names.(key{1}); %#ok<AGROW>
end
sel = strcmp(T.run, c.ref);
if any(sel), hl(end + 1) = plot(ax, xt(sel), ym(sel), 'p', 'Color', 'k', 'MarkerFaceColor', 'k', 'MarkerSize', S.ms + 8); nm{end + 1} = 'reference'; end
sel = T.cape_only;
if any(sel), hl(end + 1) = plot(ax, xt(sel), ym(sel), 'o', 'Color', S.cape, 'MarkerFaceColor', 'w', 'LineWidth', 1.4, 'MarkerSize', S.ms + 2); nm{end + 1} = 'cape only'; end
a = [xt; ym]; a = a(isfinite(a));
if o.oneone
    if o.log
        if isempty(a), a = [1 10]; end
        lim = 10 .^ [floor(log10(min(a)) * 2) / 2, ceil(log10(max(a)) * 2) / 2];
    else
        lim = [0, max([a; 1e-6]) * 1.1];
    end
    hl(end + 1) = plot(ax, lim, lim, 'k--', 'LineWidth', 1.4); nm{end + 1} = '1:1';
    xlim(ax, lim); ylim(ax, lim); axis(ax, 'square');
end
if o.log, set(ax, 'XScale', 'log', 'YScale', 'log'); end
ps_axes(ax, S, 'xlabel', xl, 'ylabel', yl, 'title', ttl);
grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
if o.legend, legend(ax, hl, nm, 'Location', 'northwest', 'FontSize', S.fs_small); end
end
