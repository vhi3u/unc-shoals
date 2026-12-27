function pf_equilibration(varargin)
% pf_equilibration(...)   extra figure: are the runs of one sweep equilibrated over the averaging span?
%
% Two panels against time, one line per run of the sweep 'sweep' (default 'v0'; any c.sweeps key):
%   left   Q_off, the offshore export of each 5-day window's mean u through the shelf-break gate
%          x = x_line (jet_xs, 63.5 km) between the strips (mSv)
%   right  shelf EKE within each window (x < x_line, between the strips, volume mean; m^2/s^2)
% Grey: the averaging span c.span. Reference run red, the others blue and green (as pf_surface_eke).
% From ps_gate (cached). The log gives each run's trend over the span, the least-squares slope as a
% percentage of the span mean per 10 days: near 0 = equilibrated.
% Writes pf_equilibration_<sweep>.png (extra/).
% Options: as ps_config, 'sweep'.

ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'sweep', 'v0'); parse(ip, varargin{:});
key = ip.Results.sweep;
c = ps_config(varargin{:}); S = ps_style();
w = c.sweeps(strcmp({c.sweeps.key}, key)); if isempty(w), error('pf_equilibration: no %s sweep in %s', key, c.cluster); end
labs = w.labels(~cellfun(@isempty, w.labels));
G = {}; nm = {};
for k = 1:numel(labs)
    try
        g = ps_gate(c, labs{k}); [~, s] = ps_value(g.r, key); G{end + 1} = g; nm{end + 1} = s; %#ok<AGROW>
    catch err
        fprintf('pf_equilibration: %s skipped (%s)\n', labs{k}, err.message);
    end
end
if isempty(G), error('pf_equilibration: no run could be read'); end
col = cols_(cellfun(@(g) strcmp(g.label, c.ref), G));

[f, pos] = ps_layout([420 420], 380, 'gx', 130, 'margin', [100 80 30 50]);
ttl = {'Offshore export', 'Shelf EKE'}; yl = {'Q_{off} (mSv)', 'Shelf EKE (m^2 s^{-2})'}; fld = {'Qoff', 'eke'};
for p = 1:2
    ax = axes(f, 'Position', pos(1, p)); hold(ax, 'on');
    tmax = max(cellfun(@(g) g.t(end), G));
    yall = cell2mat(cellfun(@(g) g.(fld{p})(:), G(:), 'UniformOutput', false));
    yr = [0, 1.1 * max(yall)];
    patch(ax, c.span([1 2 2 1]), yr([1 1 2 2]), [0.9 0.9 0.9], 'EdgeColor', 'none');
    h = gobjects(1, numel(G));
    for k = 1:numel(G)
        h(k) = plot(ax, G{k}.t, G{k}.(fld{p}), '-o', 'Color', col(k, :), 'MarkerFaceColor', col(k, :), ...
                    'MarkerEdgeColor', 'none', 'LineWidth', S.lw, 'MarkerSize', S.ms - 3);
    end
    xlim(ax, [0 tmax]); ylim(ax, yr);
    ps_axes(ax, S, 'xlabel', 'Time (days)', 'ylabel', yl{p}, 'title', ttl{p});
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
    if p == 1
        lg = legend(ax, h, nm, 'Location', 'northwest', 'FontSize', S.fs - 4, 'Box', 'off', 'AutoUpdate', 'off');
        lg.ItemTokenSize = [18 18];
    end
end
for k = 1:numel(G)                                   % trends over the span
    g = G{k}; i = g.r.use;
    fprintf('pf_equilibration: %-10s  trend over days %g-%g:  Q_off %+.1f %%/10 d (mean %.3g mSv),  EKE %+.1f %%/10 d (mean %.3g m^2/s^2)\n', ...
            g.label, c.span, trend_(g.t(i), g.Qoff(i)), mean(g.Qoff(i)), trend_(g.t(i), g.eke(i)), mean(g.eke(i)));
end
ps_save(f, c, ['pf_equilibration_' key], S);
end

% ═════════════════════════════════════════════════════════════════════════
function s = trend_(t, y)
% least-squares slope as a percentage of the mean, per 10 days
if numel(t) < 2, s = NaN; return; end
p = polyfit(t, y, 1); s = 100 * p(1) * 10 / mean(y);
end

function C = cols_(isref)
% the reference red, the others blue then green (as pf_surface_eke)
o = [0.06 0.25 0.85; 0.10 0.55 0.20; 0.55 0.30 0.70; 0.90 0.55 0.10];
C = zeros(numel(isref), 3); j = 0;
for k = 1:numel(isref)
    if isref(k), C(k, :) = [0.80 0.06 0.06]; else, j = j + 1; C(k, :) = o(min(j, end), :); end
end
end
