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
%   upwelling       the reference (no wind), then the table's tau > 0, weakest first
%   downwelling     the reference, then the table's tau < 0, weakest first
% Runs not yet there are left out (named in the log).
% One figure per sweep and conversion: pf_energy_sweep_<sweep>_<q>.png.
% Options: as ps_config; 'q' (default {'CBC', 'CBT'}), 'sweeps' (default all five).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'q', {'CBC', 'CBT'});
addParameter(ip, 'sweeps', {'Zs', 'Ls', 'v0', 'upwelling', 'downwelling'});
addParameter(ip, 'cmap', 'curl');         % a cmocean name (curl: green < 0, maroon > 0); not 'curl': its name ends the file name
parse(ip, varargin{:}); qs = cellstr(ip.Results.q); tags = cellstr(ip.Results.sweeps); cm = ip.Results.cmap;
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
    for i = 1:numel(qs), one_(c, S, E, key, qs{i}, tags{t}, cm); end
end
end

% ═════════════════════════════════════════════════════════════════════════
function one_(c, S, E, key, q, tag, cm)
lab = struct('CBC', 'C_{BC}', 'CBT', 'C_{BT}'); col = struct('CBC', S.col_eke, 'CBT', S.col_Q);
n = numel(E); v = []; P = cell(1, n); top = 0;
for k = 1:n
    e = E{k}; iy = e.y >= c.strip * 1e3 & e.y <= max(e.y) - c.strip * 1e3;
    A = e.(q)(:, iy); v = [v; A(isfinite(A))]; %#ok<AGROW>
    P{k} = mean(e.(q)(:, iy), 2, 'omitnan');
    top = max([top; abs(P{k})]);
end
t = max(prctile(abs(v), 99), eps);
[~, ~, L0] = ps_layout(1, 1); close(gcf);
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, n), [L0.map_h L0.xz_h], 'gy', 44, ...
                        'margin', [L0.left + 25 L0.bottom L0.cb_gap + L0.cb_w + 100 L0.top + 12]);
for k = 1:n
    e = E{k}; [~, s] = ps_value(e.r, key);
    ax = axes(f, 'Position', pos(1, k));
    ps_map(ax, e, e.(q), S, 'cmap', cmocean(cm, 256), 'clim', [-t t], 'x_line', e.r.x_line / 1e3, ...
           'ylabels', k == 1, 'xlabels', false, 'title', s, 'strip', c.strip, 'equal', false);
    xlim(ax, [0 c.Xmax]); ax.Position = pos(1, k);
    if k == n, ps_cbar(ax, L, S, sprintf('%s (W m^{-2})', lab.(q))); end

    ax = axes(f, 'Position', pos(2, k)); hold(ax, 'on');
    yline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8);
    plot(ax, e.x / 1e3, P{k}, '-', 'Color', col.(q), 'LineWidth', S.lw_line);
    xline(ax, e.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    xlim(ax, [0 c.Xmax]); if top > 0, ylim(ax, 1.1 * [-top top]); end
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, sprintf('%s (W m^{-2})', lab.(q)), ''));
    if top > 0, ax.YAxis.Exponent = floor(log10(top)); end
    if k > 1, set(ax, 'YTickLabel', []); end
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12); ax.Position = pos(2, k);
end
fprintf('pf_energy_sweep: %s %s, %d runs; maps to +-%.2g W/m^2, mean over y to +-%.2g W/m^2\n', tag, q, n, t, top);
nm = sprintf('pf_energy_sweep_%s_%s', tag, q); if ~strcmp(cm, 'curl'), nm = [nm '_' cm]; end
ps_save(f, c, nm, S);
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
        i = find(sign(tau) == sg); [~, o] = sort(abs(tau(i))); L = [{c.ref}, w.labels(i(o))];   % the reference (no wind) on the left
    otherwise, error('pf_energy_sweep: unknown sweep %s', tag);
end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
