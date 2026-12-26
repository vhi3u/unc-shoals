function explore_froude(varargin)
% explore_froude(...)   the densimetric (internal) Froude number of a run: where the flow is critical
%
% Not a paper figure (not in run_paper_figs). From the time_avg_3d windows
% over c.span, x <= c.Xmax, every column:
%   N^2   from the time-mean buoyancy (the model's b, else b(T, S), linear
%         EOS), dbbar/dz between wet cells, negative set to 0
%   c1    the first-mode long internal wave speed, WKB: (1/pi) int N dz (m/s)
%   Fr    |u| / c1, with |u| either
%           mean  the depth-mean speed of the time-mean flow, |(ubar, vbar)|
%           rms   the depth-mean rms speed, sqrt(<uu> + <vv>): mean flow and
%                 eddies, a measure of the flow's instantaneous speed
% Fr > 1: the flow outruns the first internal mode (supercritical), so
% Fr = 1 lines mark where it can be hydraulically controlled. Where the
% column is (nearly) unstratified c1 -> 0 and Fr is large; columns with
% c1 < 'c1min' (5 mm/s) are blanked.
% Maps of c1, Fr (mean) and Fr (rms), Fr on a log scale centred on 1 (balance),
% Fr = 1 the black line. The log has the median c1 over the shelf and the share
% of the shelf (x < x_line, between the strips) with Fr > 1 for each speed.
% Options: as ps_config, and 'run' (default c.ref), 'c1min' (m/s), 'frlim' ([0.1 10]).
% Writes explore_froude.png (explore_froude_<run> with 'run').

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'run', ''); addParameter(ip, 'c1min', 5e-3); addParameter(ip, 'frlim', [0.1 10]);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
lab = o.run; if isempty(lab), lab = c.ref; end
F = ps_fields(c, lab); r = F.r;
[c1, um, ur] = ps_froude(c, r);
c1(c1 < o.c1min | ~isfinite(F.h)) = NaN;
Fm = um ./ c1; Fr = ur ./ c1;

[~, ~, L0] = ps_layout(1, 1); close(gcf);
g = L0.cb_gap + L0.cb_w + 100;
[f, pos, L] = ps_layout([L0.map_w L0.map_w L0.map_w], L0.map_h, 'gx', [g g], ...
                        'margin', [L0.left L0.bottom g L0.top]);
cmf = S.balance; lf = log10(o.frlim);
A = {c1, log10(Fm), log10(Fr)};
ttl = {'Mode-1 wave speed', 'Mean flow', 'Mean flow + eddies'};
cl = [0 prctile(c1(isfinite(c1)), 99)];
for k = 1:3
    ax = axes(f, 'Position', pos(1, k));
    if k == 1
        ps_map(ax, F, A{k}, S, 'cmap', S.ke, 'clim', cl, 'x_line', r.x_line / 1e3, 'ylabels', true, ...
               'title', ttl{k}, 'strip', c.strip, 'equal', false);
        ax.Position = pos(1, k);
        ps_cbar(ax, L, S, 'c_1 (m s^{-1})');
    else
        ps_map(ax, F, A{k}, S, 'cmap', cmf, 'clim', lf, 'x_line', r.x_line / 1e3, 'ylabels', false, ...
               'title', ttl{k}, 'strip', c.strip, 'equal', false);
        ax.Position = pos(1, k); hold(ax, 'on');
        contour(ax, F.x / 1e3, F.y / 1e3, A{k}', [0 0], 'k-', 'LineWidth', 1.6);
        cb = ps_cbar(ax, L, S, 'Fr = |u| / c_1', 'exp', false);
        tk = 10 .^ (ceil(lf(1)):floor(lf(2))); cb.Ticks = log10(tk); cb.TickLabels = compose('%g', tk);
    end
end

% the log: over the shelf, between the strips
sh = F.x(:) / 1e3 < r.x_line / 1e3 & (F.y(:)' / 1e3 >= c.strip & F.y(:)' / 1e3 <= r.Ly / 1e3 - c.strip) & isfinite(c1);
fprintf('explore_froude: %s, days %g-%g; c1 = (1/pi) int N dz, columns with c1 < %.3g m/s blanked\n', lab, c.span, o.c1min);
fprintf('  shelf (x < %.1f km): median c1 %.3g m/s; Fr > 1: mean flow %.1f%%, with eddies %.1f%% of the area\n', ...
        r.x_line / 1e3, median(c1(sh)), 100 * mean(Fm(sh) > 1), 100 * mean(Fr(sh) > 1));
fprintf('  max Fr: mean flow %.3g, with eddies %.3g\n', max(Fm(sh)), max(Fr(sh)));
nm = 'explore_froude'; if ~isempty(o.run), nm = [nm '_' lab]; end
ps_save(f, c, nm, S);
end
