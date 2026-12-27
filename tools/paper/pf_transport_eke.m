function pf_transport_eke(varargin)
% pf_transport_eke(...)   paper figure: offshore transport and shelf EKE across the sweeps
%
% As the earlier tools/plot_full_scatter_sweeps.m: one square panel per sweep
% (shoal depth, shoal length, inflow, roughness, wind; c.sweeps), 2 x 2 tiles, each with
% ONE transport on the left axis (blue, circles) and the shelf-mean EKE on
% the right (red, squares), time means over c.span. Each panel has its own
% padded limits, so the change with the parameter is what shows.
%   'Q'  which transport (default 'Qsb_off'):
%        'Qsb_off'  offshore export through the shelf-break gate x = x_line (jet_xs, 63.5 km)
%                   between the strips (offshore cells, all depths), mSv
%        'Qs'       steered transport, the peak offshore transport through
%                   the flank gates (the theory's Q_s), mSv
%   EKE: shelf mean (x < x_line, between the strips, volume mean), m^2/s^2.
% Shoal runs only (the cape-only twins are in pf_theory / pf_friction).
% Free slip sits at the left of the z_0 axis, labelled f.s.
% Inflow panel: dashed, the proportional scaling from the reference run, Q ~ v0 (blue) and
% EKE ~ v0^2 (red); solid below dashed = less flux / EKE than the inflow alone gives. The ratios
% Q/Q_ref/(v0/v0_ref) and EKE/EKE_ref/(v0/v0_ref)^2 go to the log.
% Options: as ps_config, 'Q'.

ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'Q', 'Qsb_off'); parse(ip, varargin{:});
qf = ip.Results.Q;
qlab = struct('Qsb_off', 'Q_{off} (mSv)', 'Qs', 'Q_s (mSv)');
c = ps_config(varargin{:}); S = ps_style();
ns = numel(c.sweeps);
nc = 2; nr = ceil(ns / nc);
f = figure('Color', 'w', 'Position', [40 40 S.fig_w round(S.fig_w * 560 / 1150) * nr], 'Visible', 'off');   % S.fig_w wide (was 1150)
tl = tiledlayout(f, nr, nc, 'TileSpacing', 'normal', 'Padding', 'compact');
for k = 1:ns
    sw = c.sweeps(k);
    [v, Q, E] = collect_(c, sw, sw.labels, qf);
    fs_x = fs_pos_(sw, v);
    v(isnan(v)) = fs_x;
    ok = isfinite(v);
    ax = nexttile(tl); hold(ax, 'on');
    isv0 = strcmp(sw.key, 'v0');
    if isv0, [Qp, Ep, vv] = scale_(c, sw, v, Q, E); end   % Q ~ v0, EKE ~ v0^2 from the reference run
    yyaxis(ax, 'left');
    plot(ax, v(ok), Q(ok), '-o', 'Color', S.col_Q, 'MarkerFaceColor', S.col_Q, 'MarkerEdgeColor', 'none', ...
         'LineWidth', S.lw, 'MarkerSize', S.ms);
    yl = Q(ok);
    if isv0, hq = plot(ax, vv, Qp, '--', 'Color', S.col_Q, 'LineWidth', S.lw); yl = [yl; Qp(:)]; end
    ylim(ax, pad_(yl)); ax.YAxis(1).Color = S.col_Q; ax.YAxis(1).Exponent = 0;
    if mod(k, nc) == 1, ylabel(ax, qlab.(qf), 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
    yyaxis(ax, 'right');
    plot(ax, v(ok), E(ok), '-s', 'Color', S.col_eke, 'MarkerFaceColor', S.col_eke, 'MarkerEdgeColor', 'none', ...
         'LineWidth', S.lw, 'MarkerSize', S.ms);
    yl = E(ok);
    if isv0, he = plot(ax, vv, Ep, '--', 'Color', S.col_eke, 'LineWidth', S.lw); yl = [yl; Ep(:)]; end
    ylim(ax, pad_(yl)); ax.YAxis(2).Color = S.col_eke;
    if mod(k, nc) == 0 || k == ns, ylabel(ax, 'Shelf EKE (m^2 s^{-2})', 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
    ps_axes(ax, S, 'xlabel', sprintf('%s (%s)', sw.sym, sw.unit), 'title', title_(sw.name));
    ax.YAxis(1).Color = S.col_Q; ax.YAxis(2).Color = S.col_eke;
    xaxis_(ax, sw, v(ok), fs_x);
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12, 'XMinorGrid', 'off', 'XMinorTick', 'off');
    pbaspect(ax, [1 1 1]);
    if isv0
        lg = legend(ax, [hq he], {'\propto v_0', '\propto v_0^2'}, 'Location', 'northwest', 'FontSize', S.fs - 4, ...
                    'Box', 'off', 'AutoUpdate', 'off');
        lg.ItemTokenSize = [24 18];
    end
end
ps_save(f, c, 'pf_transport_eke', S);
end

% ═════════════════════════════════════════════════════════════════════════
function [Qp, Ep, vv] = scale_(c, sw, v, Q, E)
% proportional scaling from the reference run (else the weakest inflow): Q ~ v0, EKE ~ v0^2;
% the run ratios to the log
i0 = find(strcmp(sw.labels, c.ref), 1);
ok = isfinite(v) & isfinite(Q) & isfinite(E);
if isempty(i0) || ~ok(i0), w = find(ok); [~, j] = min(v(w)); i0 = w(j); end
vv = linspace(min(v(ok)), max(v(ok)), 50);
Qp = Q(i0) * vv / v(i0); Ep = E(i0) * (vv / v(i0)).^2;
for m = find(ok)'
    fprintf('pf_transport_eke: v0 = %.3g  Q = %.4g mSv  Q/Q_ref / (v0/v0_ref) = %.3f   EKE = %.3g  EKE/EKE_ref / (v0/v0_ref)^2 = %.3f\n', ...
            v(m), Q(m), Q(m) / Q(i0) / (v(m) / v(i0)), E(m), E(m) / E(i0) / (v(m) / v(i0))^2);
end
end

function [v, Q, E] = collect_(c, sw, labels, qf)
n = numel(labels); v = nan(n, 1); Q = nan(n, 1); E = nan(n, 1);
for m = 1:n
    if isempty(labels{m}), continue; end
    try
        F = ps_fields(c, labels{m});
    catch err
        fprintf('pf_transport_eke: %s skipped (%s)\n', labels{m}, err.message); continue;
    end
    v(m) = ps_value(F.r, sw.key);
    if F.r.free_slip && strcmp(sw.key, 'z0'), v(m) = NaN; end
    Q(m) = F.(qf); E(m) = F.eke_shelf;          % m^2/s^2
end
end

function x = fs_pos_(sw, v)
x = NaN;
if strcmp(sw.key, 'z0')
    w = v(isfinite(v) & v > 0);
    if isempty(w), x = 1e-5; else, x = min(w) / 10; end
end
end

function l = pad_(y)
y = y(isfinite(y));
if isempty(y), l = [0 1]; return; end
d = max(y) - min(y); if d == 0, d = max(abs(y(1)) * 0.1, 1e-3); end
l = [min(y) - 0.15 * d, max(y) + 0.15 * d];
end

function xaxis_(ax, sw, v, fs_x)
if strcmp(sw.scale, 'log'), set(ax, 'XScale', 'log'); end
if isfinite(fs_x)
    t = unique([fs_x; v(v > fs_x)])';
    set(ax, 'XTick', t, 'XTickLabel', [{'f.s.'}, arrayfun(@(q) sprintf('%g', q * 1e3), t(2:end), 'UniformOutput', false)]);
    xlim(ax, [fs_x / 2, max(v) * 2]); set(ax, 'XTickLabelRotation', 0);
    xlabel(ax, 'z_0 (mm)', 'FontSize', get(ax.XLabel, 'FontSize'), 'FontWeight', 'bold');
else
    d = max(v) - min(v); if d == 0, d = 1; end
    xlim(ax, [min(v) - 0.1 * d, max(v) + 0.1 * d]);
    set(ax, 'XTick', unique(v(:))', 'XTickLabelRotation', 0);   % ticks at the runs only
end
end

function t = title_(name)
% each word capitalized; the crest depth is called the shoal depth
if strcmp(name, 'crest depth'), name = 'shoal depth'; end
w = strsplit(name, ' ');
for j = 1:numel(w), w{j} = [upper(w{j}(1)) w{j}(2:end)]; end
t = strjoin(w, ' ');
end
