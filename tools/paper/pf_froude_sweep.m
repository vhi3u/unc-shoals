function pf_froude_sweep(varargin)
% pf_froude_sweep(...)   densimetric Froude number of the time-mean flow, bathymetry sweeps
%
% Layout as pf_cross_shelf_u (ps_sweep_maps), maps only: one row per bathymetry
% sweep (Z_S, L_S), one map per run of
%     Fr = |(ubar, vbar)| / c1,
% the depth-mean speed of the time-mean flow over c.span over the mode-1 long
% internal wave speed c1 = (1/pi) int N dz (WKB, from the time-mean
% stratification; ps_froude, as explore_froude's 'Mean flow' panel). Log colour
% scale centred on 1 (balance, 'frlim'), Fr = 1 the black line; thin gray
% isobaths, the shelf-break gate dashed. Columns with c1 < 'c1min' (nearly
% unstratified, Fr meaningless) are blanked. The log has, per run, the share of
% the shelf (x < x_line, between the strips) with Fr > 1.
% Options: as ps_config, 'c1min' (m/s, default 5e-3), 'frlim' (default [0.1 10]).
% Writes pf_froude_sweep.png (extra/: not a paper figure).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'c1min', 5e-3); addParameter(ip, 'frlim', [0.1 10]);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls', 'Zsh'}));
F = cell(numel(sw), 3); TW = cell(numel(sw), 3);
fprintf('pf_froude_sweep: days %g-%g, Fr = |mean depth-mean u| / c1, c1 < %.3g m/s blanked\n', c.span, o.c1min);
for k = 1:numel(sw)
    for m = 1:numel(sw(k).labels)
        F{k, m} = try_(c, sw(k).labels{m}, o.c1min);
    end
end
if all(cellfun(@isempty, F(:))), error('pf_froude_sweep: no run of the bathymetry sweeps could be read'); end
lf = log10(o.frlim); tk = ceil(lf(1)):floor(lf(2));
op = struct('map', @(q) q.lfr, 'cmap', S.balance, 'clim', lf, 'cbtitle', 'Fr = |u| / c_1', 'cb_out', true, ...
            'cbticks', tk, 'cbticklabels', {compose('%g', 10 .^ tk)}, 'maps_only', true, ...
            'after', @(ax, q) contour(ax, q.x / 1e3, q.y / 1e3, q.lfr', [0 0], 'k-', 'LineWidth', 1.6, 'HandleVisibility', 'off'));
f = ps_sweep_maps(c, S, sw, F, TW, op);
ps_save(f, c, 'pf_froude_sweep', S);
end

function q = try_(c, label, c1min)
q = [];
if isempty(label), return; end
try
    q = ps_fields(c, label); r = q.r;
    [c1, um] = ps_froude(c, r);
    c1(c1 < c1min | ~(q.h > 0)) = NaN;
    q.lfr = log10(um ./ c1);
    sh = q.x(:) < r.x_line & (q.y(:)' >= c.strip * 1e3 & q.y(:)' <= r.Ly - c.strip * 1e3) & isfinite(c1);
    fprintf('  %-28s shelf Fr > 1: %4.1f%% of the area, max Fr %.3g\n', label, 100 * mean(q.lfr(sh) > 0), 10 ^ max(q.lfr(sh)));
catch err
    fprintf('pf_froude_sweep: %s skipped (%s)\n', label, err.message); q = [];
end
end
