function T = explore_eke_twins(varargin)
% T = explore_eke_twins(...)   where the shoal adds or removes eddy energy: each run against its bare twin
%
% Not a paper figure (plots/<cluster>/extra/). Pairs every bare-shelf run of the table (labels with
% 'noshoal') with the shoal run that differs from it only in Z_S (paper_unified: the reference and
% Wm02, Wp02, Wp03 with runs 14-17). One column per pair, three rows of the depth-mean EKE over
% c.span (ps_fields eke_bar, m^2/s^2): the shoal run, the bare run (one colour scale for both
% rows, all columns), and shoal minus bare (balance, symmetric, one scale). The gate x = x_line
% dashed, the shoal's latitude y0 dotted.
%
% Log, per pair: the volume-mean EKE of each run and the difference over four boxes, shelf
% (x < x_line) and offshore (x_line .. Xmax), each upstream and downstream of the shoal (y0;
% the side the exterior flow comes from is upstream), between the strips; and the EKE-weighted
% mean x of each run over x < Xmax. Under upwelling wind the shoal lowers the shelf EKE:
%   the front pushed offshore -> the shelf loses EKE and the offshore boxes gain, mean x moves out
%   the front's growth broken -> the shelf loses EKE downstream, offshore unchanged
% T: the table of the log.
% Options: as ps_config, 'runs' (bare labels; default all of them), 'pctl' (colour scale, 99.5).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {}); addParameter(ip, 'pctl', 99.5);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); c.exclude = {}; S = ps_style();
P = pairs_(c, o.runs);
if isempty(P), error('explore_eke_twins: no bare-shelf run with a shoal twin in %s', c.toml); end
n = size(P, 1); A = cell(n, 2);
for k = 1:n
    for j = 1:2
        try, A{k, j} = ps_fields(c, P{k, j}); catch err, fprintf('explore_eke_twins: %s skipped (%s)\n', P{k, j}, err.message); end
    end
end
keep = all(~cellfun(@isempty, A), 2); P = P(keep, :); A = A(keep, :); n = size(P, 1);
if n == 0, error('explore_eke_twins: no pair could be read'); end

% the log
rows = {};
for k = 1:n
    a = A{k, 1}; b = A{k, 2}; r = a.r;
    [bx, nm] = boxes_(a, c);
    for m = 1:numel(nm)
        es = vmean_(a, bx{m}); eb = vmean_(b, bx{m});
        rows(end + 1, :) = {P{k, 1}, nm{m}, es, eb, es - eb}; %#ok<AGROW>
        fprintf('explore_eke_twins: %-34s %-18s shoal %.2e  bare %.2e  shoal - bare %+.2e m^2/s^2 (%+.0f%%)\n', ...
                P{k, 1}, nm{m}, es, eb, es - eb, 100 * (es - eb) / eb);
    end
    fprintf('explore_eke_twins: %-34s EKE-weighted mean x: shoal %.1f km, bare %.1f km (tau %g, y0 %.0f km)\n', ...
            P{k, 1}, xbar_(a, c), xbar_(b, c), r.tau, r.y0 / 1e3);
end
T = cell2table(rows, 'VariableNames', {'run', 'box', 'shoal', 'bare', 'diff'});

% the figure: one column per pair; shoal, bare, shoal - bare
[~, ~, L0] = ps_layout(1, 1); close(gcf);
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, n), repmat(L0.map_h, 1, 3), 'gy', 30, ...
                        'margin', [L0.left L0.bottom L0.cb_gap + L0.cb_w + 90 L0.top + 46]);
lab = {'Shoal EKE (m^2 s^{-2})', 'No-shoal EKE (m^2 s^{-2})', 'Shoal - no shoal (m^2 s^{-2})'};
v = []; d = [];                                       % one scale per row over every column
for k = 1:n
    iy = A{k, 1}.y / 1e3 >= c.strip & A{k, 1}.y / 1e3 <= max(A{k, 1}.y) / 1e3 - c.strip;
    a = A{k, 1}.eke_bar(:, iy); b = A{k, 2}.eke_bar(:, iy);
    v = [v; a(:); b(:)]; d = [d; a(:) - b(:)]; %#ok<AGROW>
end
top = prctile(v(isfinite(v)), o.pctl); dm = prctile(abs(d(isfinite(d))), o.pctl);
for k = 1:n
    E = {A{k, 1}.eke_bar, A{k, 2}.eke_bar}; E{3} = E{1} - E{2};
    for j = 1:3
        ax = axes(f, 'Position', pos(j, k));
        if j < 3, cm = S.ke_w; cl = [0 top]; else, cm = S.balance; cl = [-dm dm]; end
        ttl = ''; if j == 1, ttl = name_(A{k, 1}.r); end
        ps_map(ax, A{k, 1}, E{j}, S, 'cmap', cm, 'clim', cl, 'x_line', A{k, 1}.r.x_line / 1e3, ...
               'ylabels', k == 1, 'xlabels', j == 3, 'title', ttl, 'strip', c.strip, 'equal', false, ...
               'isobaths', [], 'lw_gate', S.lw_transect);
        hold(ax, 'on'); plot(ax, [0 c.Xmax], A{k, 1}.r.y0 / 1e3 * [1 1], ':', 'Color', [0.3 0.3 0.3], 'LineWidth', S.lw);
        ax.Position = pos(j, k);
        if k == n, ps_cbar(ax, L, S, lab{j}); end
    end
end
ps_save(f, c, 'explore_eke_twins', S);
end

% ═════════════════════════════════════════════════════════════════════════
function P = pairs_(c, want)
% {shoal, bare} per bare run: the shoal run identical but for Z_S
Tb = read_sweep_table(c.toml); skip = {'run_label', 'sim_days', 'Zs'};
P = cell(0, 2);
for m = find(contains({Tb.run_label}, 'noshoal'))
    if ~isempty(want) && ~ismember(Tb(m).run_label, want), continue; end
    for q = 1:numel(Tb)
        if q == m || contains(Tb(q).run_label, 'noshoal'), continue; end
        f = setdiff(union(fieldnames(Tb(m)), fieldnames(Tb(q))), skip); same = true;
        for j = 1:numel(f)
            a = []; b = [];
            if isfield(Tb(m), f{j}), a = Tb(m).(f{j}); end
            if isfield(Tb(q), f{j}), b = Tb(q).(f{j}); end
            if ~isequal(a, b), same = false; break; end
        end
        if same, P(end + 1, :) = {Tb(q).run_label, Tb(m).run_label}; break; end %#ok<AGROW>
    end
end
end

function [bx, nm] = boxes_(F, c)
% shelf / offshore x upstream / downstream of y0, between the strips (masks nx x ny)
r = F.r; x = F.x(:) / 1e3; y = F.y(:)' / 1e3;
in = y >= c.strip & y <= max(y) - c.strip;
sh = x < r.x_line / 1e3; of = x >= r.x_line / 1e3 & x <= c.Xmax;
Cd = (0.4 / log(min(r.dz) / 2 / r.z0)) ^ 2;
north = r.v0 ^ 2 + r.tau / c.rho0 / Cd >= 0;          % the exterior flow's direction (as pf_sections_energy)
up = y < r.y0 / 1e3; if ~north, up = ~up; end
bx = {sh & in & up, sh & in & ~up, of & in & up, of & in & ~up};
nm = {'shelf upstream', 'shelf downstream', 'offshore upstream', 'offshore downstream'};
end

function e = vmean_(F, m)
% volume mean of the depth-mean EKE over the mask (weights h)
w = F.h .* m; w(~isfinite(F.eke_bar)) = 0;
E = F.eke_bar; E(~isfinite(E)) = 0;
e = sum(E .* w, 'all') / sum(w, 'all');
end

function xb = xbar_(F, c)
% EKE-weighted mean x (km) over x <= Xmax, between the strips
x = F.x(:) / 1e3; y = F.y(:)' / 1e3;
m = (x <= c.Xmax) & (y >= c.strip & y <= max(y) - c.strip);
w = F.eke_bar .* F.h .* m; w(~isfinite(w)) = 0;
xb = sum(w .* x, 'all') / sum(w, 'all');
end

function s = name_(r)
if r.tau > 0, s = {'Upwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};
elseif r.tau < 0, s = {'Downwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};
else, s = {'No Wind', ''}; end
end
