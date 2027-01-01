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
% Error bars ('err'): the six 5-day windows' terms of each mean (ps_fields' Qoff_win and
% eke_tw, whose mean is eke_shelf): 'se' (default) their standard deviation / sqrt(n),
% 'sd' the standard deviation, 'none'. Neighbouring windows are correlated, so 'se'
% is a lower bound.
% Bare shelf ('bare', default true; tables with runs labelled *noshoal*): the same
% numbers without the shoal, hollow markers on a dashed line. A sweep of a shoal
% parameter (Zs, L_S) gets the bare run at the reference forcing as a dashed
% level; a forcing sweep (v0, tau) the bare runs at its values. The gap between
% filled and hollow is the shoal's part; the rest (e.g. the Ekman transport of
% the wind runs) is the shelf's.
% Q_net ('Qnet', default true): in the wind panel also the NET export through the same gate
% (Qsb_net, onshore cells included; Zhao's Fig. 8 flux), light blue triangles, on the left axis.
% Shoal runs only (the cape-only twins are in pf_theory / pf_friction).
% Free slip sits at the left of the z_0 axis, labelled f.s.
% Options: as ps_config, 'Q', 'err', 'bare'.

ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'Q', 'Qsb_off');
addParameter(ip, 'err', 'se'); addParameter(ip, 'bare', true); addParameter(ip, 'Qnet', true); parse(ip, varargin{:});
qf = ip.Results.Q; eo = ip.Results.err;
qlab = struct('Qsb_off', 'Q_{off} (mSv)', 'Qs', 'Q_s (mSv)');
c = ps_config(varargin{:}); S = ps_style();
ns = numel(c.sweeps);
nc = 2; nr = ceil(ns / nc);
f = figure('Color', 'w', 'Position', [40 40 S.fig_w round(S.fig_w * 560 / 1150) * nr], 'Visible', 'off');   % S.fig_w wide (was 1150)
tl = tiledlayout(f, nr, nc, 'TileSpacing', 'normal', 'Padding', 'compact');
B = bare_runs_(c, ip.Results.bare);
for k = 1:ns
    sw = c.sweeps(k);
    [v, Q, E, eQ, eE] = collect_(c, sw, sw.labels, qf, eo);
    fs_x = fs_pos_(sw, v);
    v(isnan(v)) = fs_x;
    ok = isfinite(v);
    [bv, bQ, bE, beQ, beE, lvl] = bare_(c, B, sw, qf, eo);
    ax = nexttile(tl); hold(ax, 'on');
    yyaxis(ax, 'left');
    mark_(ax, v(ok), Q(ok), eQ(ok), '-o', S.col_Q, true, S);
    if ~isempty(bv), mark_(ax, bv, bQ, beQ, '--o', S.col_Q, false, S, lvl, v(ok)); end
    yq = [Q(ok) - eQ(ok); Q(ok) + eQ(ok); bQ - beQ; bQ + beQ];
    hn = [];
    if ip.Results.Qnet && strcmp(sw.key, 'tau') && strcmp(qf, 'Qsb_off')   % the net export, the wind panel
        [~, N, ~, eN] = collect_(c, sw, sw.labels, 'Qsb_net', eo);
        cn = 0.45 * S.col_Q + 0.55;                   % light blue
        hn = mark_(ax, v(ok), N(ok), eN(ok), '-^', cn, true, S);
        yline(ax, 0, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', 1);
        yq = [yq; N(ok) - eN(ok); N(ok) + eN(ok)];
    end
    ylim(ax, pad_(yq)); ax.YAxis(1).Color = S.col_Q; ax.YAxis(1).Exponent = 0;
    if mod(k, nc) == 1, ylabel(ax, qlab.(qf), 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
    yyaxis(ax, 'right');
    mark_(ax, v(ok), E(ok), eE(ok), '-s', S.col_eke, true, S);
    if ~isempty(bv), mark_(ax, bv, bE, beE, '--s', S.col_eke, false, S, lvl, v(ok)); end
    ylim(ax, pad_([E(ok) - eE(ok); E(ok) + eE(ok); bE - beE; bE + beE])); ax.YAxis(2).Color = S.col_eke;
    if mod(k, nc) == 0 || k == ns, ylabel(ax, 'Shelf EKE (m^2 s^{-2})', 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
    ps_axes(ax, S, 'xlabel', sprintf('%s (%s)', sw.sym, sw.unit), 'title', title_(sw.name));
    ax.YAxis(1).Color = S.col_Q; ax.YAxis(2).Color = S.col_eke;
    xaxis_(ax, sw, v(ok), fs_x);
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12, 'XMinorGrid', 'off', 'XMinorTick', 'off');
    pbaspect(ax, [1 1 1]);
    if ~isempty(hn)
        h0 = plot(ax, NaN, NaN, '-o', 'Color', S.col_Q, 'MarkerFaceColor', S.col_Q, 'LineWidth', S.lw, 'MarkerSize', S.ms);
        legend(ax, [h0 hn], {'Q_{off}', 'Q_{net}'}, 'FontSize', S.fs_text, 'Location', 'northwest', 'Box', 'off', 'AutoUpdate', 'off');
    end
    if k == 1 && ~isempty(B)                          % key: filled = shoal, hollow dashed = bare shelf
        h1 = plot(ax, NaN, NaN, '-o', 'Color', [0.3 0.3 0.3], 'MarkerFaceColor', [0.3 0.3 0.3], 'LineWidth', S.lw, 'MarkerSize', S.ms);
        h2 = plot(ax, NaN, NaN, '--o', 'Color', [0.3 0.3 0.3], 'MarkerFaceColor', 'w', 'LineWidth', S.lw, 'MarkerSize', S.ms);
        legend(ax, [h1 h2], {'Shoal', 'No Shoal'}, 'FontSize', S.fs_text, 'Location', 'best', 'Box', 'off', 'AutoUpdate', 'off');
    end
end
ps_save(f, c, 'pf_transport_eke', S);
end

% ═════════════════════════════════════════════════════════════════════════
function [v, Q, E, eQ, eE] = collect_(c, sw, labels, qf, eo)
n = numel(labels); v = nan(n, 1); Q = nan(n, 1); E = nan(n, 1); eQ = zeros(n, 1); eE = zeros(n, 1);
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
    [eQ(m), eE(m)] = err_(F, qf, eo);
end
end

function [eQ, eE] = err_(F, qf, eo)
% error bars from the per-window terms (ps_fields' Qoff_win, eke_tw)
eQ = 0; eE = 0;
if strcmp(eo, 'none'), return; end
s = @(x) std(x, 0) / sqrt(numel(x)) ^ strcmp(eo, 'se');
if strcmp(qf, 'Qsb_off') && isfield(F, 'Qoff_win'), eQ = s(F.Qoff_win); end
if strcmp(qf, 'Qsb_net') && isfield(F, 'Qnet_win'), eQ = s(F.Qnet_win); end
if isfield(F, 'eke_tw'), eE = s(F.eke_tw); end
end

function B = bare_runs_(c, on)
% the table's bare-shelf runs (labels with 'noshoal'): label, v0, tau
B = struct('label', {}, 'v0', {}, 'tau', {});
if ~on || c.legacy || ~isfile(c.toml), return; end
T = read_sweep_table(c.toml);
for m = 1:numel(T)
    if contains(T(m).run_label, 'noshoal')
        B(end + 1) = struct('label', T(m).run_label, 'v0', val_(T(m), 'v0'), 'tau', val_(T(m), 'wind_stress')); %#ok<AGROW>
    end
end
end

function [bv, bQ, bE, beQ, beE, lvl] = bare_(c, B, sw, qf, eo)
% the bare-shelf points of one sweep: at the reference forcing for a shoal
% parameter (lvl: one value, drawn as a level), at the sweep's values for a forcing
bv = []; bQ = []; bE = []; beQ = []; beE = []; lvl = false;
if isempty(B), return; end
T = read_sweep_table(c.toml); R = T(1);
v0r = val_(R, 'v0'); tr = val_(R, 'wind_stress');
switch sw.key
    case {'Zs', 'Ls'}, pick = find([B.v0] == v0r & [B.tau] == tr); lvl = true;
    case 'v0',  pick = find([B.tau] == tr);
    case 'tau', pick = find([B.v0] == v0r);
    otherwise, return;
end
c.exclude = {};                                       % the bare reference is excluded from the sweeps
for m = pick
    try
        F = ps_fields(c, B(m).label);
    catch err
        fprintf('pf_transport_eke: %s skipped (%s)\n', B(m).label, err.message); continue;
    end
    switch sw.key, case 'v0', x = B(m).v0; case 'tau', x = B(m).tau; otherwise, x = NaN; end
    [eq, ee] = err_(F, qf, eo);
    bv(end + 1, 1) = x; bQ(end + 1, 1) = F.(qf); bE(end + 1, 1) = F.eke_shelf; %#ok<AGROW>
    beQ(end + 1, 1) = eq; beE(end + 1, 1) = ee; %#ok<AGROW>
end
if ~isempty(bv), [bv, o] = sort(bv); bQ = bQ(o); bE = bE(o); beQ = beQ(o); beE = beE(o); end
end

function h = mark_(ax, x, y, e, spec, col, filled, S, lvl, xr)
% one series with error bars; filled (shoal) or hollow on white (bare shelf);
% lvl: one bare value drawn as a dashed level across the sweep's range xr
if nargin > 8 && lvl                                  % a level: the dashed line and a +-e band
    x = [min(xr), max(xr)];
    if e > 0
        patch(ax, x([1 2 2 1]), y + e * [-1 -1 1 1], col, 'FaceAlpha', 0.12, 'EdgeColor', 'none');
    end
    h = plot(ax, x, [y y], '--', 'Color', col, 'LineWidth', S.lw);
    return;
end
if filled, fc = col; else, fc = 'w'; end
if any(e > 0)
    h = errorbar(ax, x, y, e, spec, 'Color', col, 'MarkerFaceColor', fc, 'MarkerEdgeColor', col, ...
             'LineWidth', S.lw, 'MarkerSize', S.ms, 'CapSize', 6);
else
    h = plot(ax, x, y, spec, 'Color', col, 'MarkerFaceColor', fc, 'MarkerEdgeColor', col, ...
         'LineWidth', S.lw, 'MarkerSize', S.ms);
end
end

function v = val_(r, key)
if isfield(r, key), v = r.(key); elseif strcmp(key, 'wind_stress'), v = 0; else, v = NaN; end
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
    if numel(unique(v)) <= 7, set(ax, 'XTick', unique(v(:))'); end   % ticks at the runs (crowded past 7: MATLAB's)
    set(ax, 'XTickLabelRotation', 0);
end
end

function t = title_(name)
% each word capitalized; the crest depth is called the shoal depth
if strcmp(name, 'crest depth'), name = 'shoal depth'; end
w = strsplit(name, ' ');
for j = 1:numel(w), w{j} = [upper(w{j}(1)) w{j}(2:end)]; end
t = strjoin(w, ' ');
end
