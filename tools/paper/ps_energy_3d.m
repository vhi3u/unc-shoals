function E = ps_energy_3d(c, label, varargin)
% E = ps_energy_3d(c, label, ...)   the local conversions to EKE at every level, cached
%
% As ps_energy_maps, but not integrated over depth: per unit density (m^2 s^-3)
% on the model's levels,
%   CBT   -( <u'u'> Ubar_x + <u'v'> (Ubar_y + Vbar_x) + <v'v'> Vbar_y )
%   CBC   <w'b'>,  b = g (alpha T - beta S), the model's linear EOS
% time means over c.span (the windows' means, second moments rebuilt over
% the span). x <= c.Xmax, y between the strips; every 'stride' (2) point in
% x and y (all levels). NaN below the bottom and on land.
% E.x, E.y (km), E.z (m), E.CBT, E.CBC (nx x ny x nz), E.h (wet depth, m).
% Cached in c.cache/energy3d_<label>_s<stride>.mat.

ip = inputParser; addParameter(ip, 'stride', 2); parse(ip, varargin{:}); st = ip.Results.stride;
r = ps_run(c, label);
cf = fullfile(c.cache, sprintf('energy3d_%s_s%d.mat', label, st));
if ~c.refresh && isfile(cf)
    L = load(cf, 'E');
    if L.E.stamp == r.stamp && isequal(L.E.span, c.span) && L.E.Xmax == c.Xmax, E = L.E; E.r = r; return; end
end
fprintf('ps_energy_3d: %s (days %g-%g, %d windows, stride %d) ... ', label, r.days, numel(r.use), st); t0 = tic;

f = r.favg; nx = r.nx; nz = numel(r.z);
info = ncinfo(f); have = {info.Variables.Name};
pick = @(a) a{find(ismember(a, have), 1)};
nm = struct('u', pick({'u_c', 'u'}), 'v', pick({'v_c', 'v'}), 'w', pick({'w_c', 'w'}), 'T', 'T', 'S', 'S', ...
            'uu', 'uu', 'vv', 'vv', 'uv', 'uv', 'wT', 'wT', 'wS', 'wS');
fl = fieldnames(nm);
g = 9.80665;
al = getf_(r.p, 'front_alpha', 1.67e-4); be = getf_(r.p, 'front_beta', 7.8e-4);
buoy = @(T, S) g * (al * T - be * S);

xk = r.x(1:nx) / 1e3; yk = r.y / 1e3;
ix = find(xk <= c.Xmax); ix = ix(1:st:end);
jy = find(yk >= c.strip & yk <= max(yk) - c.strip); jy = jy(1:st:end);
[CBT, CBC] = deal(nan(numel(ix), numel(jy), nz)); hh = zeros(numel(ix), numel(jy));
dz3 = reshape(r.dz, 1, 1, []);
nslab = 48;                                                     % output rows per slab
for s0 = 1:nslab:numel(jy)
    js = jy(s0:min(s0 + nslab - 1, end));                       % the rows kept
    j1 = max(js(1) - 1, 1); j2 = min(js(end) + 1, numel(yk)); nyc = j2 - j1 + 1; in = js - j1 + 1;
    A = struct(); for q = fl', A.(q{1}) = zeros(nx, nyc, nz); end
    for m = r.use(:)'
        for q = fl'
            A.(q{1}) = A.(q{1}) + double(ncread(f, nm.(q{1}), [1 j1 1 m], [nx nyc nz 1])) / numel(r.use);
        end
    end
    wet = A.T ~= 0;
    for q = fl', A.(q{1})(~wet) = NaN; end
    upup = A.uu - A.u .^ 2; vpvp = A.vv - A.v .^ 2; upvp = A.uv - A.u .* A.v;
    [Uy, Ux] = gradient(A.u, r.dy, r.dx, 1); [Vy, Vx] = gradient(A.v, r.dy, r.dx, 1);
    P = -(upup .* Ux + upvp .* (Uy + Vx) + vpvp .* Vy);
    wb = buoy(A.wT - A.w .* A.T, A.wS - A.w .* A.S);
    k = s0:s0 + numel(js) - 1;
    CBT(:, k, :) = P(ix, in, :); CBC(:, k, :) = wb(ix, in, :);
    hh(:, k) = sum(wet(ix, in, :) .* dz3, 3);
end
E = struct('x', xk(ix), 'y', yk(jy), 'z', r.z(:), 'CBT', CBT, 'CBC', CBC, 'h', hh, ...
           'label', label, 'stamp', r.stamp, 'span', c.span, 'Xmax', c.Xmax, 'stride', st);
save(cf, 'E', '-v7.3');
E.r = r;
fprintf('%.0f s\n', toc(t0));
end

function v = getf_(p, name, def)
v = def;
if isfield(p, name) && isnumeric(p.(name)) && ~isempty(p.(name)) && isfinite(p.(name)(1)), v = double(p.(name)(1)); end
end
