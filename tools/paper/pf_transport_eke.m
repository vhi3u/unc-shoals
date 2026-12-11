function pf_transport_eke(varargin)
% pf_transport_eke(...)   paper figure: offshore transport and shelf EKE against each swept parameter
%
% One column per sweep (Z_s, L_s, Z_sh, v_0, z_0, tau; c.sweeps), over c.span:
%   top     transport (mSv):
%             Q_s       steered transport, the peak over X of the offshore
%                       transport through the flank gates x = X, y0 - b .. y0
%                       (filled circles, solid)
%             Q_sb,off  shelf-break export, offshore cells through x = 47.5 km
%                       between the strips (triangles)
%             Q_sb,net  net transport through the same gate (squares, dotted)
%           cape-only twins open, gray, dashed (Q_s only)
%   bottom  shelf-mean EKE (cm^2/s^2; x < 47.5 km, between the strips, volume
%           mean), EKE rebuilt over the span; the bar spans the six
%           within-window values (steadiness, advisor's note F4). Log axis.
% PS_R is ringed. Free slip sits at the left of the z_0 axis, labelled f.s.
% Also writes pf_transport_eke.csv: every number plotted, per run.
% Options: as ps_config.

c = ps_config(varargin{:}); S = ps_style();
ns = numel(c.sweeps);
f = figure('Color', 'w', 'Position', [40 40 1900 820], 'Visible', 'off');
tl = tiledlayout(f, 2, ns, 'TileSpacing', 'compact', 'Padding', 'compact');
rows = {};
for k = 1:ns
    sw = c.sweeps(k);
    [v, Q, E, Ew, R] = collect_(c, sw, sw.labels, rows);
    [~, Qt, Et] = collect_(c, sw, sw.twins, {});
    rows = [rows; R]; %#ok<AGROW>
    fs_x = fs_pos_(sw, v, []);
    v(isnan(v)) = fs_x;
    vt = v;                       % a twin sits at its shoal run's value (its own Z_s, L_s mean nothing)
    % transport
    ax = nexttile(tl, k); hold(ax, 'on');
    ok = isfinite(v) & isfinite(Q(:, 1));
    plot(ax, v(ok), Q(ok, 1), 'o-', 'Color', S.ref, 'MarkerFaceColor', S.ref, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'Q_s');
    plot(ax, v(ok), Q(ok, 2), '^-', 'Color', [0.80 0.33 0.10], 'MarkerFaceColor', [0.80 0.33 0.10], 'LineWidth', S.lw, ...
         'MarkerSize', S.ms, 'DisplayName', 'Q_{sb,off}');
    plot(ax, v(ok), Q(ok, 3), 's:', 'Color', [0.10 0.35 0.70], 'MarkerFaceColor', [0.10 0.35 0.70], 'LineWidth', S.lw, ...
         'MarkerSize', S.ms - 1, 'DisplayName', 'Q_{sb,net}');
    okt = isfinite(vt) & isfinite(Qt(:, 1));
    if any(okt)
        [~, o] = unique(vt(okt)); vv = vt(okt); qq = Qt(okt, 1);
        plot(ax, vv(o), qq(o), 'o--', 'Color', S.cape, 'LineWidth', 1.3, 'MarkerSize', S.ms, 'DisplayName', 'Q_s cape only');
    end
    ref_ring_(ax, sw, v, Q(:, 1), c, S);
    yline(ax, 0, '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
    axes_(ax, sw, S, fs_x, '', k == 1, 'Q (mSv)', char('a' + k - 1));
    if k == 1, legend(ax, 'Location', 'best', 'FontSize', S.fs_small, 'Box', 'off'); end
    % EKE
    ax = nexttile(tl, ns + k); hold(ax, 'on');
    ok = isfinite(v) & isfinite(E);
    lo = cellfun(@(w) min([w; NaN]), Ew); hi = cellfun(@(w) max([w; NaN]), Ew);
    errorbar(ax, v(ok), E(ok), E(ok) - lo(ok), hi(ok) - E(ok), 'o-', 'Color', S.ref, 'MarkerFaceColor', S.ref, ...
             'LineWidth', S.lw, 'MarkerSize', S.ms, 'CapSize', 6, 'DisplayName', 'shoal');
    okt = isfinite(vt) & isfinite(Et);
    if any(okt)
        [~, o] = unique(vt(okt)); vv = vt(okt); ee = Et(okt);
        plot(ax, vv(o), ee(o), 'o--', 'Color', S.cape, 'LineWidth', 1.3, 'MarkerSize', S.ms, 'DisplayName', 'cape only');
    end
    ref_ring_(ax, sw, v, E, c, S);
    set(ax, 'YScale', 'log');
    axes_(ax, sw, S, fs_x, sprintf('%s (%s)', sw.sym, sw.unit), k == 1, 'shelf EKE (cm^2 s^{-2})', char('a' + ns + k - 1));
    if k == 1, legend(ax, 'Location', 'best', 'FontSize', S.fs_small, 'Box', 'off'); end
end
title(tl, sprintf('Offshore transport and shelf EKE, time mean days %g-%g', c.span), 'FontSize', S.fs_title, 'FontWeight', 'bold');
ps_save(f, c, 'pf_transport_eke', S);
if ~isempty(rows)
    T = cell2table(rows, 'VariableNames', {'sweep', 'run', 'value', 'Qs_mSv', 'xx_km', 'Qsb_off_mSv', 'Qsb_on_mSv', ...
        'Qsb_net_mSv', 'leak_mSv', 'Qin_mSv', 'Qout_mSv', 'QEk_mSv', 'eke_shelf_cm2s2', 'eke_win_min', 'eke_win_max', 'ub_cms', 'Cd'});
    writetable(T, fullfile(c.outdir, 'pf_transport_eke.csv'));
    disp(T);
end
end

% ═════════════════════════════════════════════════════════════════════════
function [v, Q, E, Ew, rows] = collect_(c, sw, labels, ~)
n = numel(labels); v = nan(n, 1); Q = nan(n, 3); E = nan(n, 1); Ew = repmat({[]}, n, 1); rows = {};
for m = 1:n
    if isempty(labels{m}), continue; end
    try
        F = ps_fields(c, labels{m});
    catch err
        fprintf('pf_transport_eke: %s skipped (%s)\n', labels{m}, err.message); continue;
    end
    v(m) = ps_value(F.r, sw.key);
    if F.r.free_slip && strcmp(sw.key, 'z0'), v(m) = NaN; end
    Q(m, :) = [F.Qs, F.Qsb_off, F.Qsb_net];
    E(m) = F.eke_shelf * 1e4; Ew{m} = F.eke_win * 1e4;
    rows(end + 1, :) = {sw.key, F.label, v(m), F.Qs, F.xx / 1e3, F.Qsb_off, F.Qsb_on, F.Qsb_net, F.leak, ...
                        F.Qin, F.Qout, F.QEk, E(m), min(Ew{m}), max(Ew{m}), 100 * F.ub, F.Cd}; %#ok<AGROW>
end
end

function x = fs_pos_(sw, v, vt)
x = NaN;
if strcmp(sw.key, 'z0')
    w = [v; vt]; w = w(isfinite(w) & w > 0);
    if isempty(w), x = 1e-5; else, x = min(w) / 10; end
end
end

function ref_ring_(ax, sw, v, y, c, S)
k = find(strcmp(sw.labels, c.ref), 1);
if ~isempty(k) && isfinite(v(k)) && isfinite(y(k))
    plot(ax, v(k), y(k), 'o', 'Color', [0.85 0.1 0.1], 'MarkerSize', S.ms + 7, 'LineWidth', 1.6, 'HandleVisibility', 'off');
end
end

function axes_(ax, sw, S, fs_x, xl, first, yl, letter)
if strcmp(sw.scale, 'log'), set(ax, 'XScale', 'log'); end
if ~first, yl = ''; end
ps_axes(ax, S, 'xlabel', xl, 'ylabel', yl, 'title', sw.name, 'letter', letter);
if isfinite(fs_x)
    t = [fs_x, 10 .^ (ceil(log10(fs_x * 5)):0)]; t = t(t <= 0.1);
    set(ax, 'XTick', t, 'XTickLabel', [{'f.s.'}, arrayfun(@(q) sprintf('10^{%d}', round(log10(q))), t(2:end), 'UniformOutput', false)]);
    xlim(ax, [fs_x / 2, 0.1]);
end
grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
end
