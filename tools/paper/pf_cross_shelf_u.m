function pf_cross_shelf_u(varargin)
% pf_cross_shelf_u(...)   paper figure: time-mean cross-shelf velocity, bathymetry sweeps
%
% Layout of the earlier vis_u_mean_sweeps.m (ps_sweep_maps): one row per
% bathymetry sweep (shoal depth Z_S, shoal length L_S; c.sweeps), one map per
% run: the depth-averaged cross-shelf
% velocity ubar = (1/H) int u dz over c.span (cm/s, > 0 offshore), with
% isobaths (5, 10, 20, 30, 40 m) and the shelf-break export gate (dashed).
% All maps share one colour scale. Right column: the depth-integrated
% cross-shelf transport per unit length, U = int u dz (m^2/s), against y
% along x = 'x_line' (default the shelf-break gate, 47.5 km), for each run
% (colour; PS_R black) and the cape-only twin (gray dashed). Integrated over
% y between the strips, U gives Q_sb,net; its positive part, the offshore
% export.
% Options: as ps_config, and 'x_line' (km, default the run's jet_xs).
% Writes pf_cross_shelf_u.png/.pdf.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'x_line', []); parse(ip, varargin{:});
c = ps_config(varargin{:}); S = ps_style();
sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls', 'Zsh'}));
F = cell(numel(sw), 3); TW = cell(numel(sw), 3);
for k = 1:numel(sw)
    for m = 1:numel(sw(k).labels)
        F{k, m} = try_(c, sw(k).labels{m}); TW{k, m} = try_(c, sw(k).twins{m});
    end
end
have = F(~cellfun(@isempty, F));
if isempty(have), error('pf_cross_shelf_u: no run of the bathymetry sweeps could be read'); end
cl = prctile(abs(cell2mat(cellfun(@(q) q.ubar(isfinite(q.ubar)), have(:), 'UniformOutput', false))), 99.5);   % m/s

o = struct('map', @(q) q.ubar, 'cmap', S.balance, 'clim', [-cl cl], 'cbtitle', 'u (m s^{-1})', 'cb_out', true, ...
           'prof', @(q) prof_(q, ip.Results.x_line), 'ylabel', '\int u dz (m^2 s^{-1})', ...
           'title', sprintf('x = %.1f km', xline_(have{1}, ip.Results.x_line)));
f = ps_sweep_maps(c, S, sw, F, TW, o);
ps_letters(f, S);
ps_save(f, c, 'pf_cross_shelf_u', S);
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_cross_shelf_u: %s skipped (%s)\n', label, err.message); end
end

function p = prof_(q, user)
[~, i] = min(abs(q.x / 1e3 - xline_(q, user))); p = q.U(i, :);
end

function xl = xline_(q, user)
if isempty(user), xl = q.r.x_line / 1e3; else, xl = user; end
end

