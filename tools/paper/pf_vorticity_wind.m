function pf_vorticity_wind(varargin)
% pf_vorticity_wind(...)   paper figure: surface vorticity and temperature across the wind sweep
%
% 'sign', 'up' (default) or 'down': upwelling-favourable (tau > 0, northward)
% or downwelling-favourable (tau < 0) winds. Columns: no wind (PS_R), then
% |tau| = 0.005, 0.01, 0.02 N/m^2 (and 0.05 for paper_sweep2 on). A daily SNAPSHOT (eddies are not in a
% time mean), the last day by default ('day'):
%   top     surface Ro = zeta / f, cmocean 'balance' on [-1 1] as vishoals
%   bottom  surface temperature on one shared scale, cmocean 'thermal'
% Isobaths 5-40 m; dashed: the shelf-break gate.
% Writes pf_vorticity_upwelling.png/.pdf or pf_vorticity_downwelling.png/.pdf.
% Options: as ps_config, 'sign', 'day' (Inf: the last snapshot), 'climRo'.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'sign', 'up'); addParameter(ip, 'day', Inf); addParameter(ip, 'climRo', [-1 1]);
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
Ta = cell2mat(cellfun(@(d) d.T(isfinite(d.T)), D(~cellfun(@isempty, D))', 'UniformOutput', false));
Tl = prctile(Ta, [0.5 99.5]);

[~, ~, L0] = ps_layout(1, 1); close(gcf);              % panels the size of pf_reference_still's maps
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, n), [L0.map_h L0.map_h], 'gy', L0.gy, ...
                        'margin', [L0.left L0.bottom L0.cb_gap + L0.cb_w + 90 L0.top]);
for row = 1:2
    axl = [];
    for k = 1:n
        ax = axes(f, 'Position', pos(row, k));
        d = D{k};
        if isempty(d), axis(ax, 'off'); text(ax, 0.5, 0.5, [labs{k} ': missing'], 'Units', 'normalized', 'HorizontalAlignment', 'center', 'Interpreter', 'none'); continue; end
        [~, s] = ps_value(d.F.r, 'tau');
        if row == 1
            ps_map(ax, d.F, d.Ro, S, 'cmap', S.balance, 'clim', o.climRo, 'x_line', d.F.r.x_line / 1e3, ...
                   'ylabels', k == 1, 'xlabels', false, 'title', sprintf('%s, day %.0f', s, d.day), ...
                   'strip', c.strip, 'equal', false);
        else
            ps_map(ax, d.F, d.T, S, 'cmap', S.thermal, 'clim', Tl, 'x_line', d.F.r.x_line / 1e3, ...
                   'ylabels', k == 1, 'xlabels', true, 'strip', c.strip, 'equal', false);
        end
        ax.Position = pos(row, k);
        axl = ax;                                   % the row's last drawn map: its colours go on the bar
    end
    if isempty(axl), continue; end
    % the bar beside the row's last column (its full height), coloured as the last drawn map
    if row == 1, lb = '\zeta / f'; else, lb = 'Surface T (°C)'; end
    ps_cbar(axl, L, S, lb, 'to', axes_at_(f, pos(row, n)));
end
ps_letters(f, S);
ps_save(f, c, ['pf_vorticity_' nm], S);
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
