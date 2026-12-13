function E = ps_energy(c, label, yband)
% E = ps_energy(c, label, yband)   band-mean x-z sections and eddy energy conversions, cached
%
% Time means over c.span (the mean of the time_avg_3d window means; second
% moments rebuilt over the span as in ps_fields, so every fluctuation shorter
% than the span counts), x <= c.Xmax, averaged over y in yband (km, [from to]).
% Cached in c.cache/energy_<label>_y<from>-<to>.mat.
%
% Sections (nx x nz, the wet-cell mean over the band; NaN where the band is dry):
%   v      alongshore velocity (m/s);  u  cross-shore
%   sig    sigma_0 (kg/m^3) from the band-mean T and S (TEOS-10 as
%          vishoals_still; linear EOS without GSW)
% Conversions, depth-integrated, then the mean over the band (W/m^2; rho0 c.rho0):
%   CBT    barotropic (shear) production, mean KE -> EKE, from the horizontal
%          Reynolds stresses and the mean horizontal shear:
%            -rho0 int [ <u'u'> dU/dx + <u'v'> (dU/dy + dV/dx) + <v'v'> dV/dy ] dz
%   CBC    baroclinic conversion, eddy PE -> EKE:  rho0 int <w'b'> dz,
%            b' = g (alpha T' - beta S'),  <w'T'> = <wT> - <w><T> (same for S)
%          alpha, beta from GSW at the local mean T, S (1.7e-4, 7.6e-4 without it)
%   > 0: the eddies gain energy. Cells next to land are left out of the
%   gradients (NaN there, as 0 in the integral).

if nargin < 3 || isempty(yband), yband = [60 140]; end
r = ps_run(c, label);
cf = fullfile(c.cache, sprintf('energy_%s_y%g-%g.mat', label, yband));
if ~c.refresh && isfile(cf)
    L = load(cf, 'E');
    if L.E.stamp == r.stamp && isequal(L.E.span, c.span) && L.E.Xmax == c.Xmax
        E = L.E; E.r = r; return;
    end
end
fprintf('ps_energy: %s (y %g-%g km, days %g-%g) ... ', label, yband, c.span); t0 = tic;

f = r.favg; nx = r.nx; nz = numel(r.z);
jb = find(r.y >= yband(1) * 1e3 & r.y <= yband(2) * 1e3);
j1 = max(jb(1) - 1, 1); j2 = min(jb(end) + 1, numel(r.y));     % one row more each side, for d/dy
ny = j2 - j1 + 1; inb = ismember(j1:j2, jb);
info = ncinfo(f); have = {info.Variables.Name};
pick = @(a) a{find(ismember(a, have), 1)};
nm = struct('u', pick({'u_c', 'u'}), 'v', pick({'v_c', 'v'}), 'w', pick({'w_c', 'w'}), 'T', 'T', 'S', 'S', ...
            'uu', 'uu', 'vv', 'vv', 'uv', 'uv', 'wT', 'wT', 'wS', 'wS');
fl = fieldnames(nm);
A = struct(); for q = fl', A.(q{1}) = zeros(nx, ny, nz); end
nw = numel(r.use);
for m = r.use(:)'
    for q = fl'
        A.(q{1}) = A.(q{1}) + double(ncread(f, nm.(q{1}), [1 j1 1 m], [nx ny nz 1])) / nw;
    end
end
wet = A.T ~= 0;
for q = fl', A.(q{1})(~wet) = NaN; end

% eddy moments over the span
upup = A.uu - A.u .^ 2; vpvp = A.vv - A.v .^ 2; upvp = A.uv - A.u .* A.v;
wpTp = A.wT - A.w .* A.T; wpSp = A.wS - A.w .* A.S;

% mean shear (NaN next to land, so those cells drop out)
[Uy, Ux] = gradient(A.u, r.dy, r.dx, 1); [Vy, Vx] = gradient(A.v, r.dy, r.dx, 1);   % outputs d/d(dim 2 = y), d/d(dim 1 = x)
P = -(upup .* Ux + upvp .* (Uy + Vx) + vpvp .* Vy);

% buoyancy flux
lat = 35.248; g = 9.81;
z3 = repmat(reshape(r.z, 1, 1, []), nx, ny, 1);
if exist('gsw_alpha', 'file')
    p = gsw_p_from_z(z3, lat);
    SA = gsw_SA_from_SP(A.S, p, 0, lat); CT = gsw_CT_from_t(SA, A.T, p);
    al = gsw_alpha(SA, CT, p); be = gsw_beta(SA, CT, p);
else
    al = 1.7e-4 * ones(size(A.T)); be = 7.6e-4 * ones(size(A.T));
end
wb = g * (al .* wpTp - be .* wpSp);

dz3 = reshape(r.dz, 1, 1, []);
zint = @(a) sum(fillmissing0_(a) .* dz3, 3);                 % nx x ny
E = struct('label', label, 'stamp', r.stamp, 'span', c.span, 'Xmax', c.Xmax, 'yband', yband);
E.x = r.x(1:nx); E.z = r.z;
E.CBT = c.rho0 * mean(zint(P(:, inb, :)), 2);
E.CBC = c.rho0 * mean(zint(wb(:, inb, :)), 2);
bm = @(a) squeeze(mean(a(:, inb, :), 2, 'omitnan'));        % band mean over wet cells: nx x nz
E.u = bm(A.u); E.v = bm(A.v);
Tb = bm(A.T); Sb = bm(A.S);
if exist('gsw_sigma0', 'file')
    pz = repmat(gsw_p_from_z(r.z(:)', lat), nx, 1);
    SA = gsw_SA_from_SP(Sb, pz, 0, lat); E.sig = gsw_sigma0(SA, gsw_CT_from_t(SA, Tb, pz));
else
    E.sig = 1027 * (1 - 1.7e-4 * (Tb - 10) + 7.6e-4 * (Sb - 35)) - 1000;
end
E.wet = isfinite(Tb);
save(cf, 'E', '-v7.3');
E.r = r;
fprintf('%.0f s\n', toc(t0));
end

function a = fillmissing0_(a), a(~isfinite(a)) = 0; end
