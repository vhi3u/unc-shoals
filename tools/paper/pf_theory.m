function pf_theory(varargin)
% pf_theory(...)   paper figure: model against the theory framework
%
% (a, b) Geometric steering (tools/steering_test.m, eps = gamma Ro_h held at
%        c.eps = 0.645, the fit to the earlier bathymetry runs, so nothing is
%        refitted here): predicted against measured steered transport Q_s =
%        Q_up(x_x) and crossing point x_x, for every unforced run (the Z_s,
%        L_s, Z_sh, v_0 and z_0 sweeps and their cape-only twins). Colour: the
%        sweep (S.sweep_col, as pf_friction); open: cape only; green ring: prediction pinned at the cape tip
%        (no test of eps).
% (c)    Wind: the extra offshore export through the shelf-break gate,
%        Q_sb,off(tau) - Q_sb,off(0), against the Ekman transport
%        |Q_Ek| = |tau| L / (rho0 f) over the coast between the strips.
%        Upwelling: the surface Ekman layer leaves offshore; downwelling: the
%        return flow leaves offshore near the bottom (advisor's T3). 1:1 line.
% (d)    Regime: shelf EKE relative to the unforced run, against
%        Q_Ek / Q_s(tau = 0), the Ekman transport against the geometric
%        steering of the same geometry (in place of Zhao's Q_Ek / Q_eddy:
%        the unforced exchange here is the steering, not eddies).
% Writes pf_theory.png/.pdf; steering_test's own figure and
% table go to the cache folder (c.cache/steering_test).
% Options: as ps_config.

c = ps_config(varargin{:}); S = ps_style();
aux = fullfile(c.cache, 'steering_test'); if ~isfolder(aux), mkdir(aux); end   % scratch, not the figure folder
keys = {'Zs', 'Ls', 'Zsh', 'v0', 'z0'};
sw = c.sweeps(ismember({c.sweeps.key}, keys));
labs = {}; grp = {};
for k = 1:numel(sw)
    for L = [sw(k).labels, sw(k).twins]
        if ~isempty(L{1}) && ~ismember(L{1}, labs), labs{end + 1} = L{1}; grp{end + 1} = sw(k).key; end %#ok<AGROW>
    end
end
T = steering_test(strcat(c.cluster, '/', labs), 'root', c.root, 'last', diff(c.span), 'strip', c.strip, ...
                  'eps', c.eps, 'name', c.cluster, 'outdir', aux);
T.sweep = repmat({''}, height(T), 1);
for k = 1:height(T)
    j = find(strcmp(labs, T.run{k}), 1); if ~isempty(j), T.sweep{k} = grp{j}; end
end

f = figure('Color', 'w', 'Position', [40 40 1700 470], 'Visible', 'off');
tl = tiledlayout(f, 1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
pan = {{'Qs_meas_mSv', 'Qs_pred_mSv', 'Q_s measured (mSv)', 'Q_s predicted (mSv)', 'steered transport'}, ...
       {'xx_meas_km', 'xx_pred_km', 'x_\times measured (km)', 'x_\times predicted (km)', 'crossing point'}};
for p = 1:2
    ax = nexttile(tl); hold(ax, 'on');
    a = T.(pan{p}{1}); b = T.(pan{p}{2});
    lim = [0, max([a; b; 1], [], 'omitnan') * 1.1];
    if p == 2, lim(1) = min([a; b], [], 'omitnan') - 2; end
    plot(ax, lim, lim, '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
    for k = 1:numel(sw)                               % the sweeps present (Z_sh is out)
        sel = strcmp(T.sweep, sw(k).key); cc = S.sweep_col.(sw(k).key);    % as pf_friction
        sh = sel & ~T.cape_only; cp = sel & T.cape_only;
        plot(ax, a(sh), b(sh), 'o', 'Color', cc, 'MarkerFaceColor', cc, 'MarkerSize', S.ms, ...
             'DisplayName', sw(k).name);
        plot(ax, a(cp), b(cp), 'o', 'Color', cc, 'MarkerFaceColor', 'w', 'MarkerSize', S.ms, 'LineWidth', 1.3, 'HandleVisibility', 'off');
    end
    pin = T.pinned_at_tip;
    if any(pin), hv = 'on'; else, hv = 'off'; end
    plot(ax, a(pin), b(pin), 'o', 'Color', [0.1 0.6 0.2], 'MarkerSize', S.ms + 6, 'LineWidth', 1.4, 'DisplayName', 'pinned at tip', 'HandleVisibility', hv);
    axis(ax, 'square'); xlim(ax, lim); ylim(ax, lim);
    e = sqrt(mean((a(~pin) - b(~pin)) .^ 2, 'omitnan'));
    ps_axes(ax, S, 'xlabel', pan{p}{3}, 'ylabel', pan{p}{4}, ...
            'title', sprintf('%s (rms %.2g)', pan{p}{5}, e));
    if p == 1, legend(ax, 'Location', 'southeast', 'FontSize', S.fs_small, 'Box', 'off'); end
end

% wind
W = c.sweeps(strcmp({c.sweeps.key}, 'tau'));
G = {};
for L = [W.labels, W.twins]
    if isempty(L{1}), continue; end
    try, G{end + 1} = ps_fields(c, L{1}); catch err, fprintf('pf_theory: %s skipped (%s)\n', L{1}, err.message); end %#ok<AGROW>
end
base = @(iscape) G(cellfun(@(g) g.r.tau == 0 && g.r.iscape == iscape, G));
ax = nexttile(tl); hold(ax, 'on');
ax2 = nexttile(tl); hold(ax2, 'on');
mx = 1; px = []; py = [];
for g = G
    q = g{1}; if q.r.tau == 0, continue; end
    b0 = base(q.r.iscape); if isempty(b0), continue; end
    b0 = b0{1};
    dQ = q.Qsb_off - b0.Qsb_off;
    col = [0.80 0.20 0.10]; if q.r.tau < 0, col = [0.10 0.35 0.75]; end
    mfc = col; if q.r.iscape, mfc = 'w'; end
    plot(ax, abs(q.QEk), dQ, 'o', 'Color', col, 'MarkerFaceColor', mfc, 'MarkerSize', S.ms, 'LineWidth', 1.3, 'HandleVisibility', 'off');
    mx = max([mx, abs(q.QEk), dQ]);
    if ~q.r.iscape
        plot(ax2, q.QEk / b0.Qs, q.eke_shelf / b0.eke_shelf, 'o', 'Color', col, 'MarkerFaceColor', col, 'MarkerSize', S.ms, ...
             'HandleVisibility', 'off');
        px(end + 1) = q.QEk / b0.Qs; py(end + 1) = q.eke_shelf / b0.eke_shelf; %#ok<AGROW>
    end
end
plot(ax, [0 mx], [0 mx], '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
plot(ax, NaN, NaN, 'o', 'Color', [0.80 0.20 0.10], 'MarkerFaceColor', [0.80 0.20 0.10], 'DisplayName', 'upwelling');
if any(cellfun(@(g) g.r.tau < 0, G))                % downwelling runs are excluded for now
    plot(ax, NaN, NaN, 'o', 'Color', [0.10 0.35 0.75], 'MarkerFaceColor', [0.10 0.35 0.75], 'DisplayName', 'downwelling');
end
plot(ax, NaN, NaN, 'o', 'Color', [0.80 0.20 0.10], 'MarkerFaceColor', 'w', 'DisplayName', 'cape only');
axis(ax, 'square');
ps_axes(ax, S, 'xlabel', '|Q_{Ek}| (mSv)', 'ylabel', '\DeltaQ_{sb,off} (mSv)', 'title', 'wind-driven export');
legend(ax, 'Location', 'northwest', 'FontSize', S.fs_small, 'Box', 'off');
yline(ax2, 1, ':', 'Color', [0.5 0.5 0.5]); xline(ax2, 0, ':', 'Color', [0.5 0.5 0.5]);
set(ax2, 'YScale', 'log'); axis(ax2, 'square');
if ~isempty(px)                                     % padded, so no point sits on the frame
    xl = [min([0, px]), max(px)]; xlim(ax2, xl + [-0.08 0.08] * max(diff(xl), 0.1));
    yl = log([min([1, py]), max([1, py])]); ylim(ax2, exp(yl + [-0.1 0.1] * max(diff(yl), 0.1)));
end
ps_axes(ax2, S, 'xlabel', 'Q_{Ek} / Q_s(\tau = 0)', 'ylabel', 'EKE / EKE(\tau = 0)', 'title', 'wind regime');
ps_save(f, c, 'pf_theory', S);
end
