function pf_cross_shelf_u(varargin)
% pf_cross_shelf_u(...)   paper figure: time-mean cross-shelf velocity, bathymetry sweeps
%
% Layout of the earlier vis_u_mean_sweeps.m (ps_sweep_maps): one row per
% bathymetry sweep (shoal depth Z_S, shoal length L_S; c.sweeps), one map per
% run: the time-mean cross-shelf velocity in the top cell over c.span (m/s,
% > 0 offshore; 'level', 'depth': the depth mean ubar = (1/H) int u dz), with
% isobaths (every 5 m to 25 m, black, 0.8 opacity) and the two transects of the line plots, thick dashed: x_line
% orange (the upper plot, its title orange), x2 purple (the lower plot).
% All maps share one colour scale. Right column: the depth-integrated
% cross-shelf transport per unit length, U = int u dz (m^2/s), against y
% along x = 'x_line' (default the shelf-break gate, jet_xs), for each run
% (PS_R red, the others green and blue) and the cape-only twin (gray dashed);
% below it, the same at x = 'x2' (default 50 km). Integrated over y between
% the strips, U gives the net transport across that x. Legend in the upper
% plot's top-right corner.
% Options: as ps_config, and 'x_line' (km, default the run's jet_xs), 'x2' (km, 50;
% 'midshoal': run by run, the coastal ramp's width plus half the shoal length,
% shoreface_L + L_S / 2, written as pf_cross_shelf_u_midshoal, extra/),
% 'level': 'surface' (default, the time-mean top-cell u) or 'depth' (the
% depth-mean ubar, written as pf_cross_shelf_u_depth, extra/); the line plots
% are the same either way.
% Writes pf_cross_shelf_u.png/.pdf.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'x_line', []); addParameter(ip, 'x2', 50); addParameter(ip, 'level', 'surface');
parse(ip, varargin{:}); sfc = strcmp(ip.Results.level, 'surface');
fld = ternary_(sfc, 'u_s', 'ubar');
mid = strcmp(ip.Results.x2, 'midshoal'); x2num = ip.Results.x2;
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
cl = prctile(abs(cell2mat(cellfun(@(q) q.(fld)(isfinite(q.(fld))), have(:), 'UniformOutput', false))), 99.5);   % m/s

o = struct('map', @(q) q.(fld), 'cmap', S.balance, 'clim', [-cl cl], 'cbtitle', 'u (m s^{-1})', 'cb_out', true, ...
           'prof', @(q) prof_(q, ip.Results.x_line, 'U'), 'ylabel', ['\int ' char(363) ' dz (m^2 s^{-1})'], ...
           'prof2', @(q) prof_(q, x2_(q, ip.Results.x2), 'U'), 'ylabel2', ['\int ' char(363) ' dz (m^2 s^{-1})'], ...
           'title2', ternary_(mid, 'x = x_r + L_S/2', sprintf('x = %g km', x2num)), ...
           'lcol', [0.06 0.25 0.85; 0.10 0.55 0.20], 'lcol_ref', [0.80 0.06 0.06], 'leg_in', true, ...
           'shoal_iso', true, 'xmarks', @(q) [xline_(q, ip.Results.x_line) x2_(q, ip.Results.x2)], ...
           'xmcol', [0.95 0.55 0.00; 0.55 0.15 0.75], 'tcol', [0.95 0.55 0.00; 0.55 0.15 0.75], ...
           'title', sprintf('x = %.1f km', xline_(have{1}, ip.Results.x_line)));
f = ps_sweep_maps(c, S, sw, F, TW, o);
ps_save(f, c, ['pf_cross_shelf_u' ternary_(sfc, '', '_depth') ternary_(mid, '_midshoal', '')], S);
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_cross_shelf_u: %s skipped (%s)\n', label, err.message); end
end

function p = prof_(q, user, fld)
[~, i] = min(abs(q.x / 1e3 - xline_(q, user))); p = q.(fld)(i, :);
end

function x = x2_(q, user)
% the second transect: a fixed x (km), or 'midshoal', the middle of the shoal's
% length past the coastal ramp, shoreface_L + L_S / 2 (km), run by run
if ~strcmp(user, 'midshoal'), x = user; return; end
xr = 10; if isfield(q.r, 'p') && isfield(q.r.p, 'shoreface_L'), xr = double(q.r.p.shoreface_L) / 1e3; end
x = xr + q.r.Ls_km / 2;
end

function xl = xline_(q, user)
if isempty(user), xl = q.r.x_line / 1e3; else, xl = user; end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
