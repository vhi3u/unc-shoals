function pf_transport_dye(varargin)
% pf_transport_dye(...)   paper figure: cross-shore volume and shelf-water transport across the sweeps
%
% As Zhao et al.'s cross-shore transport figure (volume transport and
% freshwater flux against each parameter), with the shelf-water dye in place
% of fresh water. One square panel per sweep (c.sweeps), time means over c.span,
% both at the shelf-break gate x = 47.5 km between the strips:
%   left (blue, circles)  Q_sb,off  offshore volume export, offshore cells,
%                         all depths (ps_fields), mSv
%   right (red, squares)  F_dye     net shelf-water (dye) flux offshore,
%                         int int <u dye> dy dz (ps_dye), mSv
% Shoal runs only, as pf_transport_eke. Free slip at the left of the z_0 axis.
% Options: as ps_config, and 'dye' ('F' net, default; 'F_out' offshore
% cells; 'F_eddy' the eddy part).

ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'dye', 'F'); parse(ip, varargin{:});
df = ip.Results.dye;
dlab = struct('F', 'F_{dye} (mSv)', 'F_out', 'F_{dye,off} (mSv)', 'F_eddy', 'F_{dye,eddy} (mSv)');
c = ps_config(varargin{:}); S = ps_style();
ns = numel(c.sweeps);
f = figure('Color', 'w', 'Position', [40 40 1500 1000], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'normal', 'Padding', 'compact');
for k = 1:ns
    sw = c.sweeps(k);
    [v, Q, D] = collect_(c, sw, sw.labels, df);
    fs_x = fs_pos_(sw, v);
    v(isnan(v)) = fs_x;
    ok = isfinite(v);
    ax = nexttile(tl); hold(ax, 'on');
    yyaxis(ax, 'left');
    plot(ax, v(ok), Q(ok), '-o', 'Color', S.col_Q, 'MarkerFaceColor', S.col_Q, 'MarkerEdgeColor', 'none', ...
         'LineWidth', S.lw, 'MarkerSize', S.ms);
    ylim(ax, pad_(Q(ok))); ax.YAxis(1).Exponent = 0;
    if mod(k, 3) == 1, ylabel(ax, 'Q_{sb,off} (mSv)', 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
    yyaxis(ax, 'right');
    okd = ok & isfinite(D);
    plot(ax, v(okd), D(okd), '-s', 'Color', S.col_eke, 'MarkerFaceColor', S.col_eke, 'MarkerEdgeColor', 'none', ...
         'LineWidth', S.lw, 'MarkerSize', S.ms);
    ylim(ax, pad_(D(okd)));
    if mod(k, 3) == 0 || k == ns, ylabel(ax, dlab.(df), 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
    ps_axes(ax, S, 'xlabel', sprintf('%s (%s)', sw.sym, sw.unit), 'title', sw.name);
    ax.YAxis(1).Color = S.col_Q; ax.YAxis(2).Color = S.col_eke;
    xaxis_(ax, sw, v(ok), fs_x);
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12, 'XMinorGrid', 'off', 'XMinorTick', 'off');
    pbaspect(ax, [1 1 1]);
end
ax = nexttile(tl); axis(ax, 'off'); hold(ax, 'on');
h1 = plot(ax, NaN, NaN, '-o', 'Color', S.col_Q, 'MarkerFaceColor', S.col_Q, 'LineWidth', S.lw, 'MarkerSize', S.ms);
h2 = plot(ax, NaN, NaN, '-s', 'Color', S.col_eke, 'MarkerFaceColor', S.col_eke, 'LineWidth', S.lw, 'MarkerSize', S.ms);
legend(ax, [h1 h2], {'volume, Q_{sb,off}', 'shelf water (dye)'}, 'Location', 'west', 'FontSize', S.fs_text, 'Box', 'off');
ps_save(f, c, 'pf_transport_dye', S);
end

% ═════════════════════════════════════════════════════════════════════════
function [v, Q, D] = collect_(c, sw, labels, df)
n = numel(labels); v = nan(n, 1); Q = nan(n, 1); D = nan(n, 1);
for m = 1:n
    if isempty(labels{m}), continue; end
    try
        F = ps_fields(c, labels{m});
    catch err
        fprintf('pf_transport_dye: %s skipped (%s)\n', labels{m}, err.message); continue;
    end
    v(m) = ps_value(F.r, sw.key);
    if F.r.free_slip && strcmp(sw.key, 'z0'), v(m) = NaN; end
    Q(m) = F.Qsb_off;
    try
        d = ps_dye(c, labels{m}); D(m) = d.(df);
        fprintf('pf_transport_dye: %-10s Q_sb,off %6.1f  F_dye %6.1f (eddy %5.1f, offshore cells %6.1f; in %6.1f) mSv\n', ...
                labels{m}, Q(m), d.F, d.F_eddy, d.F_out, d.Din);
    catch err
        fprintf('pf_transport_dye: %s no dye (%s)\n', labels{m}, err.message);
    end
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
end
end
