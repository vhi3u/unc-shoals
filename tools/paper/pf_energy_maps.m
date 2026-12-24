function pf_energy_maps(varargin)
% pf_energy_maps(...)   paper figures: plan-view maps of the energy reservoirs and conversions
%
% From ps_energy_maps (time means over c.span, integrated over depth), one
% column per run, between the strips, x <= c.Xmax, isobaths, the shelf-break
% gate dashed:
%   pf_energy_maps       rows MKE, EKE, MAPE (and EAPE when any run has the
%                        model's b, bb averages: runs from 2026-12-14 on), J/m^2,
%                        pmkmp 'swtth', one scale per row (0 to the 99.5th
%                        percentile over the row's runs)
%   pf_conversion_maps   rows C_BT, C_BC (W/m^2), cmocean 'balance', one
%                        symmetric scale for both rows (the 99th percentile of
%                        |C|), so the two conversions compare directly
% The files end in the sweep's name, pf_conversion_maps_<cluster>.png, and in
% the run's label if 'runs' names a single one, and in _days<from>-<to> when the span is not the default 50-80.
% The log has the shelf means (x < x_line, between the strips) per run.
% Options: as ps_config, and
%   'runs'   labels (default: PS_R, PS_cape, PS_Wp02, PS_Wm02 for the paper
%            sweeps, minus c.exclude; every run of the table otherwise)

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {});
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
tag = ['_' c.cluster]; if numel(o.runs) == 1, tag = [tag '_' o.runs{1}]; end
if ~isequal(c.span, [50 80]), tag = sprintf('%s_days%g-%g', tag, c.span); end
runs = o.runs;
if isempty(runs)
    if c.legacy, runs = {'PS_R', 'PS_cape', 'PS_Wp02', 'PS_Wm02'};
    else, T = read_sweep_table(c.toml); runs = {T.run_label}; end
end
runs = runs(~ismember(runs, c.exclude));

M = {};
for k = 1:numel(runs)
    try
        M{end + 1} = ps_energy_maps(c, runs{k}); %#ok<AGROW>
    catch err
        fprintf('pf_energy_maps: %s skipped (%s)\n', runs{k}, err.message);
    end
end
n = numel(M);
if n == 0, error('pf_energy_maps: none of the runs could be read'); end

% ── shelf means, for the log ─────────────────────────────────────────────
fprintf('\npf_energy_maps: shelf means (x < x_line, between the strips), days %g-%g\n', c.span);
fprintf('  %-20s %8s %8s %8s %8s | %8s %8s %8s\n', 'run', 'MKE', 'EKE', 'MAPE', 'EAPE', 'C_BT', 'C_BC', 'BC/BT');
for k = 1:n
    m = M{k}; sh = shelf_(m, c);
    sm = @(a) mean(a(sh), 'omitnan');
    fprintf('  %-20s %8.1f %8.2f %8.2f %8.2f | %8.5f %8.5f %8.2f\n', m.label, sm(m.MKE), sm(m.EKE), sm(m.MAPE), ...
            sm(m.EAPE), 1e3 * sm(m.CBT), 1e3 * sm(m.CBC), sm(m.CBC) / sm(m.CBT));
end
fprintf('  (J/m^2; conversions mW/m^2)\n');
nob = cellfun(@(m) ~m.hasb, M);
if any(nob), fprintf('  EAPE NaN (no b, bb averages: runs before 2026-12-14): %s\n', strjoin(cellfun(@(m) m.label, M(nob), 'UniformOutput', false), ', ')); end

% ── reservoirs ───────────────────────────────────────────────────────────
rows = {'MKE', 'EKE', 'MAPE'};
if any(cellfun(@(m) m.hasb, M)), rows{end + 1} = 'EAPE'; end
lab = struct('MKE', 'MKE', 'EKE', 'EKE', 'MAPE', 'MAPE', 'EAPE', 'EAPE');
f = grid_(c, S, M, rows, lab, 'J m^{-2}', S.ke, @(m, q) m.(q), 'seq');
ps_save(f, c, ['pf_energy_maps' tag], S);

% ── conversions ──────────────────────────────────────────────────────────
lab = struct('CBT', 'C_{BT}', 'CBC', 'C_{BC}');
f = grid_(c, S, M, {'CBT', 'CBC'}, lab, 'W m^{-2}', S.balance, @(m, q) m.(q), 'div');
ps_save(f, c, ['pf_conversion_maps' tag], S);
end

% ═════════════════════════════════════════════════════════════════════════
function f = grid_(c, S, M, rows, lab, unit, cmap, get, kind)
% fixed panels (ps_layout): each map exactly pf_reference_still's (L0.map_w x
% L0.map_h px); each row's colorbar outside its last map, its full height
n = numel(M); nr = numel(rows);
[~, ~, L0] = ps_layout(1, 1); close(gcf);
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, n), repmat(L0.map_h, 1, nr), ...
                        'margin', [L0.left L0.bottom L0.cb_gap + L0.cb_w + 100 L0.top]);
if strcmp(kind, 'div')                                % one symmetric scale for all rows
    v = cell2mat(cellfun(@(q) cell2mat(cellfun(@(m) col_(get(m, q), m, c), M(:), 'UniformOutput', false)), ...
                 rows(:), 'UniformOutput', false));
    top = max(prctile(abs(v), 99), eps);
end
for i = 1:nr
    q = rows{i};
    if strcmp(kind, 'seq')                            % one scale per row
        v = cell2mat(cellfun(@(m) col_(get(m, q), m, c), M(:), 'UniformOutput', false));
        top = max(prctile(v, 99.5), eps); cl = [0 top];
    else
        cl = [-top top];
    end
    for k = 1:n
        m = M{k}; A = get(m, q);
        ax = axes(f, 'Position', pos(i, k));
        if all(~isfinite(A(:)))
            axis(ax, 'off'); text(ax, 0.5, 0.5, 'not in this run', 'Units', 'normalized', ...
                 'HorizontalAlignment', 'center', 'FontSize', S.fs_small); continue;
        end
        ttl = ''; if i == 1, ttl = strrep(m.label, '_', '\_'); end
        ps_map(ax, m, A, S, 'cmap', cmap, 'clim', cl, 'x_line', m.r.x_line / 1e3, 'strip', c.strip, ...
               'ylabels', k == 1, 'xlabels', i == nr, 'title', ttl, 'equal', false);
        ax.Position = pos(i, k);
        if k == n, ps_cbar(ax, L, S, sprintf('%s (%s)', lab.(q), unit)); end
    end
end
end

% finite values of A between the strips, for the colour scale
function v = col_(A, m, c)
iy = m.y >= c.strip * 1e3 & m.y <= max(m.y) - c.strip * 1e3;
v = A(:, iy); v = v(isfinite(v));
end

function sh = shelf_(m, c)
[X, Y] = ndgrid(m.x, m.y);
sh = X < m.r.x_line & Y >= c.strip * 1e3 & Y <= max(m.y) - c.strip * 1e3 & m.h > 0;
end
