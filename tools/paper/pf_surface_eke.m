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
% Options: as ps_config, 'scale', 'decades'.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'scale', 'linear'); addParameter(ip, 'decades', 3);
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

o = struct('map', @(q) tr(q.eke_s), 'cmap', S.ke_w, 'clim', cl, 'cbtitle', 'EKE (m^2 s^{-2})', 'cb_out', true, ...
           'prof', @prof_, 'ylabel', 'Shelf EKE (m^2 s^{-2})', 'title', 'Shelf mean', 'logy', islog, 'shoal_iso', true, ...
           'lcol', [0.06 0.25 0.85; 0.10 0.55 0.20], 'lcol_ref', [0.80 0.06 0.06]);   % as pf_cross_shelf_u: reference red, others blue, green
if islog
    tk = ceil(cl(1)):floor(cl(2)); o.cbticks = tk;
    o.cbticklabels = arrayfun(@(e) sprintf('10^{%d}', e), tk, 'UniformOutput', false);
end
f = ps_sweep_maps(c, S, sw, F, TW, o);
ps_save(f, c, ['pf_surface_eke' ternary_(islog, '_log', '')], S);
end

function p = prof_(q)
ix = q.x < q.r.x_line;
p = mean(q.eke_s(ix, :), 1, 'omitnan');
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_surface_eke: %s skipped (%s)\n', label, err.message); end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
