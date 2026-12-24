function P = ps_pv_3d(c, label, varargin)
% P = ps_pv_3d(c, label, ...)   the potential vorticity of the time-mean state at every level, cached
%
% From the time_avg_3d means over c.span (ubar, vbar, wbar and bbar: the
% model's b average, else b(Tbar, Sbar) with the linear EOS), s^-3:
%   q    Ertel PV, (f + vbar_x - ubar_y) bbar_z + (wbar_y - vbar_z) bbar_x + (ubar_z - wbar_x) bbar_y
%   qv   its vertical part alone, (f + vbar_x - ubar_y) bbar_z
%   q0   the resting ocean's, f b0_z(z) (b0 the initial profile, the first
%        midy snapshot's deepest column, as ps_energy_maps), nz x 1
%   N0sq the median of b0_z over the shelf depth (as ps_energy_maps)
% x <= c.Xmax, y between the strips; every 'stride' (2) point in x and y, all
% levels. NaN below the bottom and on land. P.x, P.y (km), P.z (m), P.h (m).
% Cached in c.cache/pv3d_<label>_s<stride>.mat.

ip = inputParser; addParameter(ip, 'stride', 2); parse(ip, varargin{:}); st = ip.Results.stride;
r = ps_run(c, label);
cf = fullfile(c.cache, sprintf('pv3d_%s_s%d.mat', label, st));
if ~c.refresh && isfile(cf)
    L = load(cf, 'P');
    if L.P.stamp == r.stamp && isequal(L.P.span, c.span) && L.P.Xmax == c.Xmax, P = L.P; P.r = r; return; end
end
fprintf('ps_pv_3d: %s (%d windows, stride %d) ... ', label, numel(r.use), st); t0 = tic;

f = r.favg; nx = r.nx; nz = numel(r.z); zc = r.z(:);
info = ncinfo(f); have = {info.Variables.Name};
pick = @(a) a{find(ismember(a, have), 1)};
nm = struct('u', pick({'u_c', 'u'}), 'v', pick({'v_c', 'v'}), 'w', pick({'w_c', 'w'}), 'T', 'T', 'S', 'S');
hasb = ismember('b', have); if hasb, nm.b = 'b'; end
fl = fieldnames(nm);
g = 9.80665; fc = c.f;
al = getf_(r.p, 'front_alpha', 1.67e-4); be = getf_(r.p, 'front_beta', 7.8e-4);
buoy = @(T, S) g * (al * T - be * S);

% the resting ocean: b0(z), its N^2, q0 = f N^2
src = r.fmidy; if isempty(src), src = f; end
T0 = squeeze(double(ncread(src, 'T', [1 1 1 1], [Inf 1 Inf 1])));
S0 = squeeze(double(ncread(src, 'S', [1 1 1 1], [Inf 1 Inf 1])));
[~, i] = max(sum(T0 ~= 0, 2)); t0c = T0(i, :)'; s0c = S0(i, :)'; ok = t0c ~= 0;
b0 = interp1(zc(ok), buoy(t0c(ok), s0c(ok)), zc, 'linear', 'extrap');
N2 = gradient(b0, zc); N0sq = median(N2(zc >= r.Zsh & N2 > 0));

xk = r.x(1:nx) / 1e3; yk = r.y / 1e3;
ix = find(xk <= c.Xmax); ix = ix(1:st:end);
jy = find(yk >= c.strip & yk <= max(yk) - c.strip); jy = jy(1:st:end);
[Q, QV] = deal(nan(numel(ix), numel(jy), nz)); hh = zeros(numel(ix), numel(jy));
dz3 = reshape(r.dz, 1, 1, []);
nslab = 48;
for s0 = 1:nslab:numel(jy)
    js = jy(s0:min(s0 + nslab - 1, end));
    j1 = max(js(1) - 1, 1); j2 = min(js(end) + 1, numel(yk)); nyc = j2 - j1 + 1; in = js - j1 + 1;
    A = struct(); for q = fl', A.(q{1}) = zeros(nx, nyc, nz); end
    for m = r.use(:)'
        for q = fl'
            A.(q{1}) = A.(q{1}) + double(ncread(f, nm.(q{1}), [1 j1 1 m], [nx nyc nz 1])) / numel(r.use);
        end
    end
    wet = A.T ~= 0;
    if hasb, B = A.b; else, B = buoy(A.T, A.S); end
    for q = fl', A.(q{1})(~wet) = NaN; end
    B(~wet) = NaN;
    % gradient(F, hy, hx, z): outputs d/d(dim 2) = d/dy, d/d(dim 1) = d/dx, d/dz
    [Uy, Ux, Uz] = gradient(A.u, r.dy, r.dx, zc'); %#ok<ASGLU>
    [Vy, Vx, Vz] = gradient(A.v, r.dy, r.dx, zc'); %#ok<ASGLU>
    [Wy, Wx] = gradient(A.w, r.dy, r.dx, zc');
    [By, Bx, Bz] = gradient(B, r.dy, r.dx, zc');
    za = fc + Vx - Uy;
    q = za .* Bz + (Wy - Vz) .* Bx + (Uz - Wx) .* By;
    k = s0:s0 + numel(js) - 1;
    Q(:, k, :) = q(ix, in, :); QV(:, k, :) = za(ix, in, :) .* Bz(ix, in, :);
    hh(:, k) = sum(wet(ix, in, :) .* dz3, 3);
end
P = struct('x', xk(ix), 'y', yk(jy), 'z', zc, 'q', Q, 'qv', QV, 'q0', fc * N2, 'N0sq', N0sq, 'f', fc, 'h', hh, ...
           'label', label, 'stamp', r.stamp, 'span', c.span, 'Xmax', c.Xmax, 'stride', st, 'hasb', hasb);
save(cf, 'P', '-v7.3');
P.r = r;
fprintf('%.0f s\n', toc(t0));
end

function v = getf_(p, name, def)
v = def;
if isfield(p, name) && isnumeric(p.(name)) && ~isempty(p.(name)) && isfinite(p.(name)(1)), v = double(p.(name)(1)); end
end
