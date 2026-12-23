function pf_energy_sweep(varargin)
% pf_energy_sweep(...)   paper (SI) figures: eddy energy conversion across each sweep
%
% One figure per sweep, one column per run (laid out as pf_sections_energy):
%   row 1  map of the depth-integrated baroclinic conversion C_BC
%   row 2  map of the depth-integrated barotropic conversion C_BT
%   row 3  both averaged in y between the strips, against x
% Time means over c.span (ps_energy_maps), per unit density (W m^-2 over
% rho0 = m^3 s^-3, as pf_sections_energy and Zhao et al. Fig. 9). One
% symmetric colour scale for both map rows (cmocean 'balance', > 0 feeds the
% eddies), so C_BC and C_BT compare directly; one y-axis for the line panels.
% Isobaths and the gate x = x_line dashed.
% Sweeps (each run that differs from the reference in one parameter):
%   Zs, Ls, v0      c.sweeps (the reference among them)
%   upwelling       the reference (no wind), then the table's tau > 0, weakest first
%   downwelling     the reference, then the table's tau < 0, weakest first
% Runs not yet there are left out (named in the log).
% Writes pf_energy_sweep_<sweep>.png.
% Options: as ps_config; 'sweeps' (default all five), 'cmap' (a cmocean name,
% default 'balance'; another one ends the file name).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'sweeps', {'Zs', 'Ls', 'v0', 'upwelling', 'downwelling'});
addParameter(ip, 'cmap', 'balance');
parse(ip, varargin{:}); tags = cellstr(ip.Results.sweeps); cm = ip.Results.cmap;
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
    one_(c, S, E, key, tags{t}, cm);
end
end

% ═════════════════════════════════════════════════════════════════════════
function one_(c, S, E, key, tag, cm)
qs = {'CBC', 'CBT'}; lab = {'C_{BC}', 'C_{BT}'}; col = {S.col_eke, S.col_Q};
n = numel(E); v = []; P = cell(2, n); top = 0;
for k = 1:n
    e = E{k}; iy = e.y >= c.strip * 1e3 & e.y <= max(e.y) - c.strip * 1e3;
    for i = 1:2
        A = e.(qs{i}) / c.rho0; E{k}.(qs{i}) = A;            % W m^-2 -> m^3 s^-3
        B = A(:, iy); v = [v; B(isfinite(B))]; %#ok<AGROW>
        P{i, k} = mean(B, 2, 'omitnan'); top = max([top; abs(P{i, k})]);
    end
end
t = max(prctile(abs(v), 99), eps);
un = 'm^3 s^{-3}';
[~, ~, L0] = ps_layout(1, 1); close(gcf);
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, n), [L0.map_h L0.map_h L0.xz_h], 'gy', [L0.gy 44], ...
                        'margin', [L0.left + 25 L0.bottom L0.cb_gap + L0.cb_w + 100 L0.top + 12]);
for k = 1:n
    e = E{k}; [~, s] = ps_value(e.r, key);
    for i = 1:2
        ax = axes(f, 'Position', pos(i, k));
        ps_map(ax, e, e.(qs{i}), S, 'cmap', cmocean(cm, 256), 'clim', [-t t], 'x_line', e.r.x_line / 1e3, ...
               'ylabels', k == 1, 'xlabels', false, 'title', ternary_(i == 1, s, ''), 'strip', c.strip, 'equal', false);
        xlim(ax, [0 c.Xmax]); ax.Position = pos(i, k);
        if k == 1
            text(ax, 0.96, 0.97, lab{i}, 'Units', 'normalized', 'HorizontalAlignment', 'right', ...
                 'VerticalAlignment', 'top', 'FontSize', S.fs, 'FontWeight', 'bold', ...
                 'BackgroundColor', 'w', 'EdgeColor', 'k', 'Margin', 2);
        end
        if k == n && i == 1
            ps_cbar(ax, L, S, sprintf('Conversion (%s)', un), 'to', axes_at_(f, pos(1, n, 2, 1)));
        end
    end

    ax = axes(f, 'Position', pos(3, k)); hold(ax, 'on');
    yline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8, 'HandleVisibility', 'off');
    h = gobjects(1, 2);
    for i = 1:2, h(i) = plot(ax, e.x / 1e3, P{i, k}, '-', 'Color', col{i}, 'LineWidth', S.lw_line); end
    xline(ax, e.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1, 'HandleVisibility', 'off');
    xlim(ax, [0 c.Xmax]); if top > 0, ylim(ax, 1.1 * [-top top]); end
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, sprintf('Mean in y (%s)', un), ''));
    if top > 0, ax.YAxis.Exponent = floor(log10(top)); end
    if k > 1, set(ax, 'YTickLabel', []); end
    if k == n, legend(ax, h, lab, 'Location', 'northeast', 'FontSize', S.fs, 'Box', 'off'); end
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12); ax.Position = pos(3, k);
end
fprintf('pf_energy_sweep: %s, %d runs; maps to +-%.2g m^3/s^3, means over y to +-%.2g m^3/s^3\n', tag, n, t, top);
nm = sprintf('pf_energy_sweep_%s', tag); if ~strcmp(cm, 'balance'), nm = [nm '_' cm]; end
ps_save(f, c, nm, S);
end

function a = axes_at_(f, P)
% a hidden axes at P, to place the bar beside both map rows
a = axes(f, 'Position', P, 'Visible', 'off', 'HitTest', 'off');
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
