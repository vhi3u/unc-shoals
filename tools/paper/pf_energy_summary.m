function pf_energy_summary(varargin)
% pf_energy_summary(...)   paper figure: shelf-mean eddy energy conversion across the sweeps
%
% As pf_transport_eke: one square panel per sweep (c.sweeps: shoal depth,
% shoal length, inflow, wind), 2 x 2 tiles. In each, the baroclinic
% conversion C_BC (red, squares) and the barotropic C_BT (blue, circles),
% depth integrated, time means over c.span (ps_energy_maps), averaged over
% the shelf (x <= x_line, the gate at the shelf break, between the strips),
% per unit density (W m^-2 over rho0 = m^3 s^-3, as pf_sections_energy).
% Both on one axis, so their sizes compare; > 0 feeds the eddies. The
% values of every run go to the log.
% Writes pf_energy_summary.png. Options: as ps_config.

c = ps_config(varargin{:}); S = ps_style();
ns = numel(c.sweeps);
nc = 2; nr = ceil(ns / nc);
f = figure('Color', 'w', 'Position', [40 40 S.fig_w round(S.fig_w * 560 / 1150) * nr], 'Visible', 'off');   % S.fig_w wide (was 1150)
tl = tiledlayout(f, nr, nc, 'TileSpacing', 'normal', 'Padding', 'compact');
qs = {'CBC', 'CBT'}; lab = {'C_{BC}', 'C_{BT}'}; col = {S.col_eke, S.col_Q}; mk = {'-s', '-o'};
for k = 1:ns
    sw = c.sweeps(k);
    [v, C] = collect_(c, sw);
    [v, o] = sort(v); C = C(o, :); ok = isfinite(v);
    ax = nexttile(tl); hold(ax, 'on');
    yline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8, 'HandleVisibility', 'off');
    h = gobjects(1, 2);
    for i = 1:2
        h(i) = plot(ax, v(ok), C(ok, i), mk{i}, 'Color', col{i}, 'MarkerFaceColor', col{i}, ...
                    'MarkerEdgeColor', 'none', 'LineWidth', S.lw, 'MarkerSize', S.ms);
    end
    y = C(ok, :); y = [y(:); 0]; y = y(isfinite(y));
    if ~isempty(y), d = max(y) - min(y); if d == 0, d = 1; end, ylim(ax, [min(y) - 0.12 * d, max(y) + 0.12 * d]); end
    ps_axes(ax, S, 'xlabel', sprintf('%s (%s)', sw.sym, sw.unit), 'title', title_(sw.name), ...
            'ylabel', ternary_(mod(k, nc) == 1, 'Shelf-mean conversion (m^3 s^{-3})', ''));
    w = v(ok); dv = max(w) - min(w); if dv == 0, dv = 1; end
    if ~isempty(w), xlim(ax, [min(w) - 0.1 * dv, max(w) + 0.1 * dv]); set(ax, 'XTick', unique(w(:))', 'XTickLabelRotation', 0); end
    if strcmp(sw.scale, 'log'), set(ax, 'XScale', 'log'); end
    if k == 1, legend(ax, h, lab, 'Location', 'best', 'FontSize', S.fs, 'Box', 'off'); end
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12, 'XMinorGrid', 'off', 'XMinorTick', 'off');
    pbaspect(ax, [1 1 1]);
end
ps_save(f, c, 'pf_energy_summary', S);
end

% ═════════════════════════════════════════════════════════════════════════
function [v, C] = collect_(c, sw)
n = numel(sw.labels); v = nan(n, 1); C = nan(n, 2);
for m = 1:n
    try
        e = ps_energy_maps(c, sw.labels{m});
    catch err
        fprintf('pf_energy_summary: %s skipped (%s)\n', sw.labels{m}, err.message); continue;
    end
    v(m) = ps_value(e.r, sw.key);
    shelf = (e.x(:) <= e.r.x_line) & (e.y(:)' >= c.strip * 1e3 & e.y(:)' <= max(e.y) - c.strip * 1e3);
    C(m, 1) = mean(e.CBC(shelf & isfinite(e.CBC)), 'omitnan') / c.rho0;
    C(m, 2) = mean(e.CBT(shelf & isfinite(e.CBT)), 'omitnan') / c.rho0;
    fprintf('pf_energy_summary: %-40s %s = %-8g  C_BC %.3g  C_BT %.3g m^3/s^3 (shelf mean)\n', ...
            sw.labels{m}, sw.key, v(m), C(m, 1), C(m, 2));
end
end

function t = title_(name)
% each word capitalized; the crest depth is called the shoal depth
if strcmp(name, 'crest depth'), name = 'shoal depth'; end
w = strsplit(name, ' ');
for j = 1:numel(w), w{j} = [upper(w{j}(1)) w{j}(2:end)]; end
t = strjoin(w, ' ');
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
