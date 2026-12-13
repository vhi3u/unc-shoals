function D = ps_dye(c, label)
% D = ps_dye(c, label)   shelf-water (dye) fluxes of one cape_dye run, means over c.span
%
% The dye is 1 in the water that enters through the south inflow strip inshore
% of the shelf break and 0 elsewhere (src/flow_over_shoals_sweep.jl, CAPE_DYE),
% so a dye flux is the volume transport of shelf water: the counterpart of
% Zhao et al.'s freshwater flux. Read from the gate files of
% src/cape_dye_output.jl (5-day means: cape_shelf.nc at x = jet_xs, cape_south.nc
% at the south strip's inner edge), windows ending inside c.span. No cache:
% the gates are small.
%   F       net dye flux through the shelf-break gate, between the strips,
%           int int <u dye> dy dz (mSv, > 0 offshore)
%   F_eddy  its eddy part, F minus int int <u><dye> dy dz (mSv)
%   F_out   offshore cells only, int max(int <u dye> dz, 0) dy (mSv)
%   Din     dye entering at the south gate inshore of the shelf break (mSv)
%   x_gate  the gate's x (m)

r = ps_run(c, label);
d = r.dir;
fs = fullfile(d, 'cape_shelf.nc'); fsth = fullfile(d, 'cape_south.nc');
if ~isfile(fs), error('ps_dye: %s has no cape_shelf.nc (not a cape_dye run?)', label); end
G = gate_(fs, 'y_aca', {'u', 'dye', 'udye'});
use = find(G.t > c.span(1) + 1e-6 & G.t <= c.span(2) + 1e-6);
if isempty(use), use = numel(G.t); end
m = @(g, v) mean(g.(v)(:, :, use), 3);
s = c.strip * 1e3;
in = G.s > s & G.s < r.Ly - s;
dy = G.s(2) - G.s(1);
qt = sum(m(G, 'udye'), 2) * G.dz;                       % m^2/s per y
qm = sum(m(G, 'u') .* m(G, 'dye'), 2) * G.dz;
D.label = label;
D.F = sum(qt(in)) * dy / 1e3;
D.F_eddy = D.F - sum(qm(in)) * dy / 1e3;
D.F_out = sum(max(qt(in), 0)) * dy / 1e3;
D.x_gate = G.gate;
D.Din = NaN;
if isfile(fsth)
    H = gate_(fsth, 'x_caa', {'v', 'vdye'});
    us = find(H.t > c.span(1) + 1e-6 & H.t <= c.span(2) + 1e-6); if isempty(us), us = numel(H.t); end
    q = sum(mean(H.vdye(:, :, us), 3), 2) * H.dz;
    D.Din = sum(q(H.s < G.gate)) * (H.s(2) - H.s(1)) / 1e3;
end
D.days = c.span;
end

% ═════════════════════════════════════════════════════════════════════════
function g = gate_(f, along, names)
% a gate slice as (along, z, time), its coordinate, dz, position, times (days)
g.s = double(ncread(f, along)); g.s = g.s(:);
z = double(ncread(f, 'z_aac'));
g.dz = abs(z(2) - z(1));
g.t = double(ncread(f, 'time')) / 86400; g.t = g.t(:);
try, g.gate = double(ncreadatt(f, '/', 'gate_m')); catch, g.gate = NaN; end
for k = 1:numel(names)
    a = double(ncread(f, names{k})); a(~isfinite(a)) = 0;
    g.(names{k}) = reshape(a, numel(g.s), numel(z), []);
end
end
