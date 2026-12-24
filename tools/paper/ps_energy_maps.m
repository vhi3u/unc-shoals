function M = ps_energy_maps(c, label)
% M = ps_energy_maps(c, label)   plan-view maps of the energy reservoirs and conversions, cached
%
% Time means over c.span (the mean of the time_avg_3d window means; second
% moments rebuilt over the span, as ps_fields and ps_energy), x <= c.Xmax, all
% y. Everything is integrated over depth (wet cells; NaN on land). Cached in
% c.cache/energymaps_<label>.mat.
%
% Reservoirs (J/m^2, rho0 c.rho0):
%   MKE   mean kinetic energy       rho0 int 1/2 (ubar^2 + vbar^2) dz
%   EKE   eddy kinetic energy       rho0 int 1/2 (<u'u'> + <v'v'>) dz
%   MAPE  available potential energy of the time-mean state, the exact local
%         form (Holliday & McIntyre 1981, as tools/ape_budget.m):
%             rho0 int E(bbar, z) dz,  E = int_{z_r}^{z} (b0(z') - bbar) dz' >= 0
%         against b0(z), the initial profile (first midy snapshot, deepest
%         column): the runs start horizontally uniform, so all of it was made
%         by the flow. b = g (alpha T - beta S), the model's linear equation of
%         state (alpha, beta from the run's metadata, front_alpha/front_beta;
%         Oceananigans' defaults 1.67e-4, 7.8e-4), so bbar = b(Tbar, Sbar) exactly
%   EAPE  eddy available potential energy, quasi-geostrophic:
%             rho0 int (<bb> - <b>^2) / (2 N0^2) dz
%         N0^2 the median of db0/dz over the shelf depth. Needs the model's
%         b and bb averages (runs from 2026-12-14 on); NaN without them.
% Conversions to eddy kinetic energy (W/m^2), as ps_energy:
%   CBT   barotropic (shear production)
%            -rho0 int [ <u'u'> Ubar_x + <u'v'> (Ubar_y + Vbar_x) + <v'v'> Vbar_y ] dz
%   CBC   baroclinic, rho0 int <w'b'> dz,  <w'b'> = g (alpha <w'T'> - beta <w'S'>),
%         the same linear EOS
%   > 0: the eddies gain energy.
% The rest of the Lorenz cycle (W/m^2), for pf_energy_cycle:
%   CPE   MAPE -> EAPE, the eddy buoyancy flux down the mean gradient (QG, as EAPE):
%            -rho0 int ( <u'b'> bbar_x + <v'b'> bbar_y ) / N0^2 dz,
%         <u'b'> = g (alpha <u'T'> - beta <u'S'>), the same linear EOS
%   CM    MAPE -> MKE, the mean vertical buoyancy flux against b0:
%            rho0 int wbar (bbar - b0) dz
%   WIND  the wind's work on the mean flow, tau vbar(top) (tau along y, N/m^2)
% Also M.h, the wet depth (m), so ps_map can take M for its F.

r = ps_run(c, label);
cf = fullfile(c.cache, sprintf('energymaps_%s.mat', label));
if ~c.refresh && isfile(cf)
    L = load(cf, 'M');
    if isfield(L.M, 'ver') && L.M.ver == ver_() && L.M.stamp == r.stamp && isequal(L.M.span, c.span) && L.M.Xmax == c.Xmax
        M = L.M; M.r = r; return;
    end
end
fprintf('ps_energy_maps: %s (days %g-%g, %d windows) ... ', label, r.days, numel(r.use)); t0 = tic;

f = r.favg; nx = r.nx; ny = numel(r.y); nz = numel(r.z);
info = ncinfo(f); have = {info.Variables.Name};
pick = @(a) a{find(ismember(a, have), 1)};
nm = struct('u', pick({'u_c', 'u'}), 'v', pick({'v_c', 'v'}), 'w', pick({'w_c', 'w'}), 'T', 'T', 'S', 'S', ...
            'uu', 'uu', 'vv', 'vv', 'uv', 'uv', 'wT', 'wT', 'wS', 'wS', ...
            'uT', 'uT', 'uS', 'uS', 'vT', 'vT', 'vS', 'vS');
hasb = all(ismember({'b', 'bb'}, have));
if hasb, nm.b = 'b'; nm.bb = 'bb'; end
fl = fieldnames(nm);
g = 9.80665; rho0 = c.rho0;                     % Oceananigans' gravitational acceleration
al = getf_(r.p, 'front_alpha', 1.67e-4); be = getf_(r.p, 'front_beta', 7.8e-4);
buoy = @(T, S) g * (al * T - be * S);
dz3 = reshape(r.dz, 1, 1, []);

% ── reference profile b0(z) and the APE density ─────────────────────────
src = r.fmidy; if isempty(src), src = f; end
T0 = squeeze(double(ncread(src, 'T', [1 1 1 1], [Inf 1 Inf 1])));
S0 = squeeze(double(ncread(src, 'S', [1 1 1 1], [Inf 1 Inf 1])));
[~, i] = max(sum(T0 ~= 0, 2)); t0c = T0(i, :)'; s0c = S0(i, :)'; ok = t0c ~= 0;
if numel(t0c) ~= nz, error('ps_energy_maps: the reference section has %d levels, the averages %d', numel(t0c), nz); end
bcol = buoy(t0c(ok), s0c(ok));
b0 = interp1(r.z(ok), bcol, r.z, 'linear', 'extrap');
[Ef, ~] = ape_density_(r.z, r.dz, b0);
N2 = gradient(b0, r.z); N0sq = median(N2(r.z >= r.Zsh & N2 > 0));

% ── in y slabs (one halo row each side for d/dy) ─────────────────────────
out = {'MKE', 'EKE', 'MAPE', 'EAPE', 'CBT', 'CBC', 'CPE', 'CM', 'WIND', 'h'};
for q = out, M.(q{1}) = nan(nx, ny); end
nslab = 96;
for js = 1:nslab:ny
    je = min(js + nslab - 1, ny);
    j1 = max(js - 1, 1); j2 = min(je + 1, ny); nyc = j2 - j1 + 1; in = (js:je) - j1 + 1;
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
    z3 = repmat(reshape(r.z, 1, 1, []), nx, nyc, 1);
    wb = buoy(A.wT - A.w .* A.T, A.wS - A.w .* A.S);
    bbar = buoy(A.T, A.S);
    ub = buoy(A.uT - A.u .* A.T, A.uS - A.u .* A.S); vb = buoy(A.vT - A.v .* A.T, A.vS - A.v .* A.S);
    [By, Bx] = gradient(bbar, r.dy, r.dx, 1);
    bp = bbar - repmat(reshape(b0, 1, 1, []), nx, nyc, 1);            % the mean state's buoyancy anomaly
    E = Ef(bbar, z3); E(~wet) = NaN;

    zi = @(a) sum(fill0_(a(:, in, :)) .* dz3, 3);
    land = ~any(wet(:, in, :), 3);
    put = @(a) setland_(a, land);
    M.h(:, js:je) = put(sum(wet(:, in, :) .* dz3, 3));
    M.MKE(:, js:je) = put(rho0 * zi(0.5 * (A.u .^ 2 + A.v .^ 2)));
    M.EKE(:, js:je) = put(rho0 * zi(0.5 * (upup + vpvp)));
    M.MAPE(:, js:je) = put(rho0 * zi(E));
    M.CBT(:, js:je) = put(rho0 * zi(P));
    M.CBC(:, js:je) = put(rho0 * zi(wb));
    M.CPE(:, js:je) = put(-rho0 * zi((ub .* Bx + vb .* By) / N0sq));
    M.CM(:, js:je) = put(rho0 * zi(A.w .* bp));
    [~, kt] = max(r.z); vt = A.v(:, in, kt); vt(~isfinite(vt)) = 0;    % the top level
    M.WIND(:, js:je) = put(r.tau * vt);
    if hasb, M.EAPE(:, js:je) = put(rho0 * zi((A.bb - A.b .^ 2) / (2 * N0sq))); end
end
M.h(isnan(M.h)) = 0;
M.ver = ver_(); M.label = label; M.stamp = r.stamp; M.span = c.span; M.Xmax = c.Xmax; M.hasb = hasb; M.N0sq = N0sq;
M.alpha = al; M.beta = be;
M.x = r.x(1:nx); M.y = r.y; M.b0 = b0; M.z = r.z;
save(cf, 'M', '-v7.3');
M.r = r;
fprintf('%.0f s%s\n', toc(t0), ternary_(hasb, '', ' (no b, bb in the output: EAPE NaN)'));
end

% ═════════════════════════════════════════════════════════════════════════
function v = ver_()
v = 2;           % bump to rebuild old caches (2: CPE, CM, WIND)
end

function v = getf_(p, name, def)
v = def;
if isfield(p, name) && isnumeric(p.(name)) && ~isempty(p.(name)) && isfinite(p.(name)(1)), v = double(p.(name)(1)); end
end

% local APE density E(b, z), as tools/ape_budget.m: water lighter (denser) than
% any reference water has z_r at the surface (floor)
function [Ef, zrf] = ape_density_(z, dz, b0)
zf = linspace(min(z) - dz(1) / 2, max(z) + dz(end) / 2, 20001)';
if z(1) > z(end), zf = linspace(min(z) - dz(end) / 2, max(z) + dz(1) / 2, 20001)'; end
bf = interp1(z, b0, zf, 'linear', 'extrap');
bf = cummax(bf);
bf = bf + (0:numel(bf) - 1)' * 1e-12 * max(abs(bf));
Bf = cumtrapz(zf, bf);
zrf = @(b) interp1(bf, zf, min(max(b, bf(1)), bf(end)));
Bz = @(zq) interp1(zf, Bf, zq, 'linear', 'extrap');
Ef = @(b, zq) ape_e_(b, zq, zrf, Bz);
end

function E = ape_e_(b, zq, zrf, Bz)
zr = zrf(b);
E = max((Bz(zq + 0 * b) - Bz(zr)) - b .* (zq - zr), 0);
end

function a = fill0_(a), a(~isfinite(a)) = 0; end
function a = setland_(a, land), a(land) = NaN; end
function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
