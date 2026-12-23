function pf_energy_sweep(varargin)
% pf_energy_sweep(...)   paper figures: energy conversions across the sweeps
%
% The layout of pf_cross_shelf_u (ps_sweep_maps): one row per sweep, one map
% per run of the depth-integrated conversion to eddy kinetic energy (time mean
% over c.span, ps_energy_maps), one shared symmetric colour scale (W m^-2,
% cmocean 'balance'). Right column, as Zhao et al.'s conversion panels: C_BC
% (solid) and C_BT (dashed) against x, averaged in y between the strips, for
% each run of the row (colour; the reference black; > 0 feeds the eddies).
% Two sets ('set', default both):
%   bathy    rows Z_S and L_S (c.sweeps)        pf_energy_sweep_<q>.png
%   forcing  rows wind (tau = -0.02, 0, +0.02 N m^-2; the table's runs nearest
%            |tau| = 0.02) and inflow v_0       pf_energy_sweep_forcing_<q>.png
% One figure per conversion and set ('q', default {'CBC', 'CBT'}).
% Options: as ps_config, 'q', 'set'.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'q', {'CBC', 'CBT'}); addParameter(ip, 'set', {'bathy', 'forcing'});
parse(ip, varargin{:}); o0 = ip.Results; qs = cellstr(o0.q); sets = cellstr(o0.set);
c = ps_config(varargin{:}); S = ps_style();
for st = 1:numel(sets)
    switch sets{st}
        case 'bathy'
            sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls'})); sfx = '';
        case 'forcing'
            sw = c.sweeps(ismember({c.sweeps.key}, {'tau', 'v0'})); sfx = 'forcing_';
            [~, o] = sort(cellfun(@(k) find(strcmp(k, {'tau', 'v0'})), {sw.key})); sw = sw(o);
            for k = 1:numel(sw)
                if strcmp(sw(k).key, 'tau'), sw(k).labels = wind_three_(c, sw(k).labels); end
            end
        otherwise, error('pf_energy_sweep: unknown set %s', sets{st});
    end
    if isempty(sw), fprintf('pf_energy_sweep: no %s sweep in %s\n', sets{st}, c.cluster); continue; end
    one_set_(c, S, sw, qs, sfx);
end
end

function one_set_(c, S, sw, qs, sfx)
F = cell(numel(sw), 3); TW = cell(numel(sw), 3);
for k = 1:numel(sw)
    for m = 1:min(3, numel(sw(k).labels))
        try, F{k, m} = ps_energy_maps(c, sw(k).labels{m});
        catch err, fprintf('pf_energy_sweep: %s skipped (%s)\n', sw(k).labels{m}, err.message); end
    end
end
have = F(~cellfun(@isempty, F));
if isempty(have), fprintf('pf_energy_sweep: no run of these sweeps could be read\n'); return; end

lab = struct('CBT', 'C_{BT}', 'CBC', 'C_{BC}');
for i = 1:numel(qs)
    q = qs{i}; div = any(strcmp(q, {'CBT', 'CBC'}));
    v = cell2mat(cellfun(@(m) col_(m.(q), m, c), have(:), 'UniformOutput', false));
    if isempty(v), fprintf('pf_energy_sweep: no %s in these runs\n', q); continue; end
    if div, t = max(prctile(abs(v), 99), eps); cl = [-t t]; cm = S.balance; un = 'W m^{-2}';
    else, cl = [0 max(prctile(v, 99.5), eps)]; cm = S.ke; un = 'J m^{-2}'; end
    o = struct('map', @(m) m.(q), 'cmap', cm, 'clim', cl, 'cbtitle', sprintf('%s (%s)', lab.(q), un), ...
               'side', @(ax, Fr, col, S, key) side_(ax, Fr, col, S, c, key), 'side_xlabel', 'x (km)', ...
               'ylabel', 'Conversion (W m^{-2})', 'title', 'Mean over y', 'prof', []);
    f = ps_sweep_maps(c, S, sw, F, TW, o);
    ps_save(f, c, ['pf_energy_sweep_' sfx q], S);
end
end

% ═════════════════════════════════════════════════════════════════════════
function [h, nm] = side_(ax, Fr, col, S, c, key)
% C_BC (solid) and C_BT (dashed) against x, mean over y between the strips
h = gobjects(0); nm = {}; top = 0; x1 = 0;
yline(ax, 0, '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
for m = 1:numel(Fr)
    q = Fr{m}; if isempty(q), continue; end
    cc = col(m, :); lw = S.lw_line; if strcmp(q.label, c.ref), cc = S.ref; lw = S.lw_line + 0.6; end
    iy = q.y >= c.strip * 1e3 & q.y <= max(q.y) - c.strip * 1e3;
    x = q.x / 1e3; bc = mean(q.CBC(:, iy), 2, 'omitnan'); bt = mean(q.CBT(:, iy), 2, 'omitnan');
    h(end + 1) = plot(ax, x, bc, '-', 'Color', cc, 'LineWidth', lw); %#ok<AGROW>
    plot(ax, x, bt, '--', 'Color', cc, 'LineWidth', lw, 'HandleVisibility', 'off');
    [~, nm{end + 1}] = ps_value(q.r, key); %#ok<AGROW>
    top = max([top; abs(bc); abs(bt)]); x1 = max(x1, max(x)); xg = q.r.x_line / 1e3;
end
h(end + 1) = plot(ax, NaN, NaN, '-', 'Color', [0.4 0.4 0.4], 'LineWidth', S.lw_line); nm{end + 1} = 'C_{BC}';
h(end + 1) = plot(ax, NaN, NaN, '--', 'Color', [0.4 0.4 0.4], 'LineWidth', S.lw_line); nm{end + 1} = 'C_{BT}';
if top > 0
    xline(ax, xg, '--', 'Color', S.gate, 'LineWidth', 1, 'HandleVisibility', 'off');
    ylim(ax, 1.1 * [-top top]); ax.YAxis.Exponent = floor(log10(top));
end
xlim(ax, [0 min(c.Xmax, x1)]);
end

% finite values of A between the strips, for the colour scale
function v = col_(A, m, c)
iy = m.y >= c.strip * 1e3 & m.y <= max(m.y) - c.strip * 1e3;
v = A(:, iy); v = v(isfinite(v));
end

function L = wind_three_(c, labels)
% downwelling, no wind, upwelling: the table's runs nearest |tau| = 0.02 N/m^2
L = labels; if ~isfile(c.toml), L = labels(1:min(3, end)); return; end
T = read_sweep_table(c.toml); lab = {T.run_label};
tau = zeros(1, numel(labels));
for k = 1:numel(labels)
    r = T(find(strcmp(lab, labels{k}), 1)); if isfield(r, 'wind_stress'), tau(k) = r.wind_stress; end
end
L = labels(tau == 0);
for sg = [-1 1]
    i = find(sign(tau) == sg); if isempty(i), continue; end
    [~, j] = min(abs(abs(tau(i)) - 0.02) - 1e-6 * abs(tau(i)));
    if sg < 0, L = [labels(i(j)), L]; else, L = [L, labels(i(j))]; end %#ok<AGROW>
end
end
