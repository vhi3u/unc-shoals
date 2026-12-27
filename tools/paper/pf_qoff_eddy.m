function pf_qoff_eddy(varargin)
% pf_qoff_eddy(...)   extra figure: the offshore export split into its mean-flow and eddy parts
%
% Through the shelf-break gate x = x_line (jet_xs, 63.5 km) between the strips, all depths, over
% c.span, for the runs of the sweep 'sweep' (default 'v0'; any c.sweeps key). From ps_gate:
%   mean flow  Q_mean, the export of the time-mean u, sum of max(ubar, 0) dA (= Q_off of transport_eke)
%   eddies     Q_eddy = Q_gross - Q_mean, Q_gross = sum <max(u, 0)> dA the gross offshore exchange
%              with the fluctuations (u taken Gaussian, its variance <uu> - ubar^2). An eddy's
%              volume flux averages to zero in an Eulerian mean, so this is exchange: water an eddy
%              carries offshore and returns onshore elsewhere on the gate.
%   left   stacked bars: Q_mean (dark) and Q_eddy (light) for each run (mSv)
%   right  the eddies' share Q_eddy / Q_gross (%)
% The log gives the numbers, and the Gaussian check at the surface (6-hourly snapshots: the exact
% gross exchange / the Gaussian estimate; near 1 = the estimate holds).
% Writes pf_qoff_eddy_<sweep>.png (extra/).
% Options: as ps_config, 'sweep'.

ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'sweep', 'v0'); parse(ip, varargin{:});
key = ip.Results.sweep;
c = ps_config(varargin{:}); S = ps_style();
w = c.sweeps(strcmp({c.sweeps.key}, key)); if isempty(w), error('pf_qoff_eddy: no %s sweep in %s', key, c.cluster); end
labs = w.labels(~cellfun(@isempty, w.labels));
G = {}; val = [];
for k = 1:numel(labs)
    try
        g = ps_gate(c, labs{k}); v = ps_value(g.r, key); G{end + 1} = g; val(end + 1) = v; %#ok<AGROW>
    catch err
        fprintf('pf_qoff_eddy: %s skipped (%s)\n', labs{k}, err.message);
    end
end
if isempty(G), error('pf_qoff_eddy: no run could be read'); end
[val, o] = sort(val); G = G(o); n = numel(G);
Qm = cellfun(@(g) g.Qmean, G); Qe = cellfun(@(g) g.Qeddy, G); Qg = Qm + Qe;
for k = 1:n
    fprintf('pf_qoff_eddy: %-10s %s = %-6g Q_mean %.3g  Q_eddy %.3g  Q_gross %.3g mSv  eddy share %.0f %%   surface check exact/Gaussian %.2f\n', ...
            G{k}.label, w.sym, val(k), Qm(k), Qe(k), Qg(k), 100 * Qe(k) / Qg(k), G{k}.chk(1) / G{k}.chk(2));
end

tl = arrayfun(@(v) sprintf('%g', v), val, 'UniformOutput', false);
[f, pos] = ps_layout([420 420], 380, 'gx', 130, 'margin', [100 80 30 50]);
ax = axes(f, 'Position', pos(1, 1)); hold(ax, 'on');
b = bar(ax, 1:n, [Qm(:) Qe(:)], 0.6, 'stacked', 'EdgeColor', 'none');
b(1).FaceColor = S.col_Q; b(2).FaceColor = 0.45 * S.col_Q + 0.55;
ylim(ax, [0 1.25 * max(Qg)]); xlim(ax, [0.4 n + 0.6]);
set(ax, 'XTick', 1:n, 'XTickLabel', tl);
ps_axes(ax, S, 'xlabel', sprintf('%s (%s)', w.sym, w.unit), 'ylabel', 'Offshore export (mSv)', 'title', 'Mean flow and eddies');
lg = legend(ax, b, {'Mean flow', 'Eddies'}, 'Location', 'northwest', 'FontSize', S.fs - 4, 'Box', 'off');
lg.ItemTokenSize = [18 18];
grid(ax, 'on'); set(ax, 'GridAlpha', 0.12, 'XGrid', 'off');

ax = axes(f, 'Position', pos(1, 2)); hold(ax, 'on');
plot(ax, 1:n, 100 * Qe ./ Qg, '-o', 'Color', S.col_Q, 'MarkerFaceColor', S.col_Q, 'MarkerEdgeColor', 'none', ...
     'LineWidth', S.lw, 'MarkerSize', S.ms);
ylim(ax, [0 100]); xlim(ax, [0.4 n + 0.6]);
set(ax, 'XTick', 1:n, 'XTickLabel', tl);
ps_axes(ax, S, 'xlabel', sprintf('%s (%s)', w.sym, w.unit), 'ylabel', 'Eddy share (%)', 'title', 'Q_{eddy} / Q_{gross}');
grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
ps_save(f, c, ['pf_qoff_eddy_' key], S);
end
