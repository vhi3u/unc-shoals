function pf_energy_sweep(varargin)
% pf_energy_sweep(...)   paper figures: eddy energy conversion across each sweep
%
% Laid out as pf_sections_energy: one column per run of a sweep. Top: the
% map of the depth-integrated conversion to eddy kinetic energy (time mean
% over c.span, ps_energy_maps), one symmetric colour scale per figure
% (W m^-2, cmocean 'balance', > 0 feeds the eddies), isobaths and the gate
% x = x_line dashed. Below each map: the same conversion averaged in y
% between the strips, against x, on one y-axis for the figure.
% Sweeps (each run that differs from the reference in one parameter):
%   Zs, Ls, v0      c.sweeps (the reference among them)
%   upwelling       the table's tau > 0, weakest first
%   downwelling     the table's tau < 0, weakest first
% Runs not yet there are left out (named in the log).
% One figure per sweep and conversion: pf_energy_sweep_<sweep>_<q>.png.
% Options: as ps_config; 'q' (default {'CBC', 'CBT'}), 'sweeps' (default all five).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'q', {'CBC', 'CBT'});
addParameter(ip, 'sweeps', {'Zs', 'Ls', 'v0', 'upwelling', 'downwelling'});
parse(ip, varargin{:}); qs = cellstr(ip.Results.q); tags = cellstr(ip.Results.sweeps);
c = ps_config(varargin{:}); S = ps_style();
for t = 1:numel(tags)
    [labels, key] = sweep_(c, tags{t});
    if isempty(labels), fprintf('pf_energy_sweep: no %s sweep in %s\n', tags{t}, c.cluster); continue; end
    E = {};
    for m = 1:numel(labels)
        try, E{end + 1} = ps_energy_maps(c, labels{m}); %#ok<AGROW>
        catch err, fprintf('pf_energy_sweep: %s left out (%s)\n', labels{m}, err.message); end
    end
    if isempty(E), continue; end
    for i = 1:numel(qs), one_(c, S, E, key, qs{i}, tags{t}); end
end
end

% ═════════════════════════════════════════════════════════════════════════
function one_(c, S, E, key, q, tag)
lab = struct('CBC', 'C_{BC}', 'CBT', 'C_{BT}'); col = struct('CBC', S.col_eke, 'CBT', S.col_Q);
n = numel(E); v = []; P = cell(1, n); top = 0;
for k = 1:n
    e = E{k}; iy = e.y >= c.strip * 1e3 & e.y <= max(e.y) - c.strip * 1e3;
    A = e.(q)(:, iy); v = [v; A(isfinite(A))]; %#ok<AGROW>
    P{k} = mean(e.(q)(:, iy), 2, 'omitnan');
    top = max([top; abs(P{k})]);
end
t = max(prctile(abs(v), 99), eps);
f = figure('Color', 'w', 'Position', [40 40 430 * n + 220 1000], 'Visible', 'off');
tl = tiledlayout(f, 3, n, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:n
    e = E{k}; [~, s] = ps_value(e.r, key);
    ax = nexttile(tl, k, [2 1]);
    ps_map(ax, e, e.(q), S, 'cmap', S.balance, 'clim', [-t t], 'x_line', e.r.x_line / 1e3, ...
           'ylabels', k == 1, 'xlabels', false, 'title', s, 'strip', c.strip, 'equal', false);
    xlim(ax, [0 c.Xmax]);
    if k == n
        cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.FontSize = S.fs;
        cb.Label.String = sprintf('%s (W m^{-2})', lab.(q)); cb.Label.FontSize = S.fs;
        if t < 0.01, cb.Ruler.Exponent = floor(log10(t)); end
    end

    ax = nexttile(tl, 2 * n + k); hold(ax, 'on');
    yline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8);
    plot(ax, e.x / 1e3, P{k}, '-', 'Color', col.(q), 'LineWidth', S.lw_line);
    xline(ax, e.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    xlim(ax, [0 c.Xmax]); if top > 0, ylim(ax, 1.1 * [-top top]); end
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, sprintf('%s (W m^{-2})', lab.(q)), ''));
    if top > 0, ax.YAxis.Exponent = floor(log10(top)); end
    if k > 1, set(ax, 'YTickLabel', []); end
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
end
fprintf('pf_energy_sweep: %s %s, %d runs; maps to +-%.2g W/m^2, mean over y to +-%.2g W/m^2\n', tag, q, n, t, top);
ps_save(f, c, sprintf('pf_energy_sweep_%s_%s', tag, q), S);
end

function [L, key] = sweep_(c, tag)
% the runs of one sweep, in order, and the ps_value key for their titles
L = {}; key = tag;
switch tag
    case {'Zs', 'Ls', 'v0'}
        w = c.sweeps(strcmp({c.sweeps.key}, tag));
        if ~isempty(w), L = w.labels; end
    case {'upwelling', 'downwelling'}
        key = 'tau';
        w = c.sweeps(strcmp({c.sweeps.key}, 'tau'));
        if isempty(w) || ~isfile(c.toml), return; end
        T = read_sweep_table(c.toml); lab = {T.run_label}; tau = zeros(1, numel(w.labels));
        for k = 1:numel(w.labels)
            r = T(find(strcmp(lab, w.labels{k}), 1)); if isfield(r, 'wind_stress'), tau(k) = r.wind_stress; end
        end
        sg = 1; if strcmp(tag, 'downwelling'), sg = -1; end
        i = find(sign(tau) == sg); [~, o] = sort(abs(tau(i))); L = w.labels(i(o));
    otherwise, error('pf_energy_sweep: unknown sweep %s', tag);
end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
