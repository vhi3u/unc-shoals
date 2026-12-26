function pf_surface_eke(varargin)
% pf_surface_eke(...)   paper figure: surface EKE for the bathymetry sweeps
%
% Layout as pf_cross_shelf_u (ps_sweep_maps): one row per bathymetry sweep (Z_S, L_S),
% one map per run, of the surface EKE rebuilt over c.span,
%     EKE = 1/2 [ (mean<uu> - mean<u>^2) + (mean<vv> - mean<v>^2) ]
% at the top level (m^2/s^2), pmkmp 'swtth' as vishoals' KE but white at 0 (S.ke_w), one shared
% scale; its colorbar outside, right of each row's last map, as pf_cross_shelf_u
% (the same layout, so the same figure size). Right column: its alongshore profile, the mean over x < x_line (63.5 km)
% (the shelf), against y; cape-only twins gray dashed.
% 'scale': 'linear' (default) or 'log' (log10 colour scale, 'decades' below
% the shared 99.5th percentile, default 3).
% Writes pf_surface_eke.png/.pdf or pf_surface_eke_log.png/.pdf.
% 'cmap': 'ke_w' (default), 'solar' (dark at 0), 'solar_w' (reversed, white at 0),
% or any cmocean name; other than the default, the file name gets _<cmap> (in extra/).
% Options: as ps_config, 'scale', 'decades', 'cmap'.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'scale', 'linear'); addParameter(ip, 'decades', 3); addParameter(ip, 'cmap', 'ke_w');
parse(ip, varargin{:}); o = ip.Results; islog = strcmp(o.scale, 'log');
c = ps_config(varargin{:}); S = ps_style();
sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls', 'Zsh'}));
F = cell(numel(sw), 3); TW = cell(numel(sw), 3);
for k = 1:numel(sw)
    for m = 1:numel(sw(k).labels)
        F{k, m} = try_(c, sw(k).labels{m}); TW{k, m} = try_(c, sw(k).twins{m});
    end
end
have = F(~cellfun(@isempty, F));
if isempty(have), error('pf_surface_eke: no run of the bathymetry sweeps could be read'); end
allE = cell2mat(cellfun(@(q) q.eke_s(isfinite(q.eke_s)), have(:), 'UniformOutput', false));   % m^2/s^2
top = prctile(allE, 99.5);
if islog, cl = [log10(top) - o.decades, log10(top)]; else, cl = [0 top]; end
tr = @(E) ternary_(islog, log10(max(E, 10 ^ cl(1))), E);

cmo = o.cmap; cm = cmap_(S, cmo);
o = struct('map', @(q) tr(q.eke_s), 'cmap', cm, 'clim', cl, 'cbtitle', 'EKE (m^2 s^{-2})', 'cb_out', true, ...
           'prof', @prof_, 'ylabel', 'Shelf EKE (m^2 s^{-2})', 'title', 'Shelf mean', 'logy', islog, 'shoal_iso', true);
if islog
    tk = ceil(cl(1)):floor(cl(2)); o.cbticks = tk;
    o.cbticklabels = arrayfun(@(e) sprintf('10^{%d}', e), tk, 'UniformOutput', false);
end
f = ps_sweep_maps(c, S, sw, F, TW, o);
ps_save(f, c, ['pf_surface_eke' ternary_(islog, '_log', '') ternary_(strcmp(cmo, 'ke_w'), '', ['_' cmo])], S);
end

function p = prof_(q)
ix = q.x < q.r.x_line;
p = mean(q.eke_s(ix, :), 1, 'omitnan');
end

function m = cmap_(S, name)
% 'ke_w' (default): swtth, white at 0; 'solar': cmocean solar, dark at 0;
% 'solar_w': solar reversed (yellow low, dark high), its low end blended to white
switch name
    case 'ke_w', m = S.ke_w;
    case 'solar', m = cmocean('solar', 256);
    case 'solar_w'
        m = flipud(cmocean('solar', 256)); n0 = round(0.12 * 256); w = linspace(1, 0, n0)';
        m(1:n0, :) = w .* [1 1 1] + (1 - w) .* m(n0, :);
    otherwise, m = cmocean(name, 256);
end
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_surface_eke: %s skipped (%s)\n', label, err.message); end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
