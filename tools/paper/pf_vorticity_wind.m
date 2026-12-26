function pf_vorticity_wind(varargin)
% pf_vorticity_wind(...)   paper figure: surface vorticity and temperature across the wind sweep
%
% 'sign', 'up' (default) or 'down': upwelling-favourable (tau > 0, northward)
% or downwelling-favourable (tau < 0) winds. Columns: no wind (PS_R), then
% |tau| = 0.005, 0.01, 0.02 N/m^2 (and 0.05 for paper_sweep2 on). A daily SNAPSHOT (eddies are not in a
% time mean), the last day by default ('day'). One row of maps, 'field':
%   'Ro'    surface Ro = zeta / f, cmocean 'balance' on [-1 1] as vishoals (default)
%   'T'     surface temperature on one shared scale, cmocean 'thermal'
% Titles as pf_sections_energy (No wind stress; Upwelling / Downwelling over
% tau); the snapshot's day goes to the log. Isobaths every 2.5 m over the shoal (5-22.5 m), 5 m
% down the shelf break, 10, 20, 30, 40 m thicker; dashed: the shelf-break gate.
% 'sign', 'pair': the condensed version, three columns: no wind, then the
% downwelling and the upwelling run at |tau| = 'tau' (default 0.02 N/m^2, the
% nearest in the table); pf_vorticity_condensed.png (pf_temperature_condensed for 'T').
% Writes pf_vorticity_<upwelling|downwelling>.png ('Ro') or
% pf_temperature_<upwelling|downwelling>.png ('T').
% Options: as ps_config, 'sign' ('up', 'down', 'pair'), 'tau', 'field', 'day' (Inf: the last snapshot), 'climRo'.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'sign', 'up'); addParameter(ip, 'field', 'Ro'); addParameter(ip, 'tau', 0.02); addParameter(ip, 'day', Inf); addParameter(ip, 'climRo', [-1 1]);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
if strcmp(o.sign, 'up'), labs = {'PS_R', 'PS_Wp005', 'PS_Wp01', 'PS_Wp02'}; nm = 'upwelling';
else, labs = {'PS_R', 'PS_Wm005', 'PS_Wm01', 'PS_Wm02'}; nm = 'downwelling'; end
if strcmp(c.cluster, 'paper_sweep2')        % |tau| = 0.05 too
    labs{end + 1} = strrep(labs{end}, '02', '05');
end
if ~c.legacy     % the reference, then the table's winds of this sign, weakest first
    w = c.sweeps(strcmp({c.sweeps.key}, 'tau')); labs = {c.ref};
    if ~isempty(w)
        i0 = find(strcmp(w.labels, c.ref));
        if strcmp(o.sign, 'up'), labs = [labs, w.labels(i0 + 1:end)]; else, labs = [labs, flip(w.labels(1:i0 - 1))]; end
    end
    if strcmp(o.sign, 'pair'), labs = pair_(c, w, o.tau); nm = 'condensed'; end
    if isinf(o.day), o.day = c.span(2); end   % the same day in every run (the reference runs longer)
end
n = numel(labs); D = cell(1, n);
for k = 1:n
    try
        F = ps_fields(c, labs{k});
        D{k} = snap_(F, o.day);
    catch err
        fprintf('pf_vorticity_wind: %s skipped (%s)\n', labs{k}, err.message);
    end
end
if all(cellfun(@isempty, D)), error('pf_vorticity_wind: no run could be read'); end
for k = find(~cellfun(@isempty, D)), fprintf('pf_vorticity_wind: %s, day %.0f\n', labs{k}, D{k}.day); end   % the day, here (not in the titles)
isT = strcmp(o.field, 'T');
if isT
    Ta = cell2mat(cellfun(@(d) d.T(isfinite(d.T)), D(~cellfun(@isempty, D))', 'UniformOutput', false));
    cl = prctile(Ta, [0.5 99.5]); cmap = S.thermal; lb = 'Surface T (°C)'; fn = 'pf_temperature_';
else
    cl = o.climRo; cmap = S.balance; lb = '\zeta / f'; fn = 'pf_vorticity_';
end

[~, ~, L0] = ps_layout(1, 1); close(gcf);              % panels the size of pf_reference_still's maps
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, n), L0.map_h, ...
                        'margin', [L0.left L0.bottom L0.cb_gap + L0.cb_w + 90 L0.top + 46]);   % two-line titles
axl = [];
for k = 1:n
    ax = axes(f, 'Position', pos(1, k));
    d = D{k};
    if isempty(d), axis(ax, 'off'); text(ax, 0.5, 0.5, [labs{k} ': missing'], 'Units', 'normalized', 'HorizontalAlignment', 'center', 'Interpreter', 'none'); continue; end
    if isT, A = d.T; else, A = d.Ro; end
    ps_map(ax, d.F, A, S, 'cmap', cmap, 'clim', cl, 'x_line', d.F.r.x_line / 1e3, ...
           'ylabels', k == 1, 'xlabels', true, 'title', name_(d.F.r), ...
           'strip', c.strip, 'equal', false, ...
           'isobaths', S.iso_dense, 'iso_major', S.iso_major, 'iso_lw', S.lw_iso_map);
    ax.Position = pos(1, k);
    axl = ax;                                       % the last drawn map: its colours go on the bar
end
% the bar beside the last column (its full height), coloured as the last drawn map
if ~isempty(axl), ps_cbar(axl, L, S, lb, 'to', axes_at_(f, pos(1, n))); end
ps_save(f, c, [fn nm], S);
end

function s = name_(r)
% the column titles of pf_sections_energy, two lines: the regime, then tau
if r.iscape, s = 'Cape only';
elseif r.tau > 0, s = {'Upwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};
elseif r.tau < 0, s = {'Downwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};
else, s = {'No wind stress', ''};
end
end

function L = pair_(c, w, t)
% no wind (the reference), then the downwelling and the upwelling run nearest |tau| = t
L = {c.ref}; if isempty(w) || ~isfile(c.toml), return; end
T = read_sweep_table(c.toml); lab = {T.run_label}; tau = zeros(1, numel(w.labels));
for k = 1:numel(w.labels)
    r = T(find(strcmp(lab, w.labels{k}), 1)); if isfield(r, 'wind_stress'), tau(k) = r.wind_stress; end
end
for sg = [-1 1]
    i = find(sign(tau) == sg); if isempty(i), continue; end
    [~, j] = min(abs(abs(tau(i)) - t)); L{end + 1} = w.labels{i(j)}; %#ok<AGROW>
end
end

function a = axes_at_(f, P)
% a hidden axes at P, to place a bar against the last column even when its run is missing
a = axes(f, 'Position', P, 'Visible', 'off', 'HitTest', 'off');
end

function d = snap_(F, day)
f = F.r.ftop;
if isempty(f), error('no top_*.nc'); end
t = double(ncread(f, 'time')) / 86400;
if isinf(day), m = numel(t); else, [~, m] = min(abs(t - day)); end
nx = numel(F.x); ny = numel(F.y);
rd = @(v) squeeze(double(ncread(f, v, [1 1 1 m], [nx ny 1 1])));
d.T = rd('T'); land = d.T == 0; d.T(land) = NaN;
try, d.Ro = rd('Ro'); catch, d.Ro = nan(nx, ny); end
d.Ro(land) = NaN; d.day = t(m); d.F = F;
end
