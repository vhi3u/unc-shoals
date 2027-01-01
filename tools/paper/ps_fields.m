function F = ps_fields(c, label)
% F = ps_fields(c, label)   the reduced time-mean fields of one run, cached
%
% Reads the run's time_avg_3d windows inside c.span ONCE (x <= c.Xmax) and
% keeps what the figures need, in c.cache/<label>.mat (rebuilt when the
% output file is newer, the span changes, or c.refresh). Means are over the
% whole span: the mean of the window means. Second moments are rebuilt over
% the span from the window means of uu, vv, so
%     EKE = 1/2 [ (mean<uu> - (mean<u>)^2) + (mean<vv> - (mean<v>)^2) ]
% holds every fluctuation shorter than the span, not just the 5-day window.
%
% Maps (nx x ny, x <= Xmax; NaN on land):
%   h      wet depth (m, from the wet cells; partial cells ignored)
%   U, V   depth-integrated u, v (m^2/s);  ubar = U / h
%   Uoff   depth-integrated offshore part int max(u, 0) dz of the mean u (m^2/s)
%   psi    recirculation streamfunction int_0^x V dx' (m^3/s), 0 at the coast
%   eke_s  surface EKE (m^2/s^2);  eke_bar  depth-mean EKE
%   T_s    surface T;  dT_s  surface T minus the inflow row's at the same x
%   u_s    surface (top-cell) u (m/s)
% Shoal-axis section y = y0 (nx x nz): u_ax, w_ax, T_ax, sig_ax (sigma_0,
%   kg/m^3, as vishoals_still: S as SP, T in situ, TEOS-10), wet_ax, Psi_ax the
%   overturning -int_{-H}^{z} (u - U/h) dz' (m^2/s) on that one row;
% Meridional overturning (nx x nz), the whole shelf between the strips (r.ja):
%   Psi_y   int_z^0 int u dy dz' (m^3/s): 0 at the surface, > 0 offshore above
%           onshore below; at the bottom the net transport across x
%   wet_y   wet in any row of r.ja (the deepest bottom along y)
%   sig_y   sigma_0 (kg/m^3) of T and S averaged along y over the wet rows of
%           r.ja (as sig_ax), NaN where no row is wet
%   Psi_b, wet_b, sig_b   the same over the shoal band y0 +- psi_band (5 km)
%           alone: the band lies on the shoal, so its bottom is the shoal's
% Gates (c.strip, x_line = jet_xs):
%   Qsb_off, Qsb_on, Qsb_net   shelf-break export through x = x_line between
%       the strips, all depths, from the offshore (u > 0) and onshore cells (mSv)
%   X, Qoff(X), Qup(X)   the flank gates x = X over y0 - b .. y0, and the
%       upstream inflow inshore of X at the inflow row (mSv, X <= 65 km)
%   Qs, xx               steered transport: the peak of Qoff, and where
%   leak                 Qup(xx) - Qoff(xx): what crosses the ridge inshore of xx
%   Qin, Qout            inflow and outflow rows, x <= Xmax (mSv)
% Scalars:
%   eke_shelf    shelf-mean EKE (x < x_line, between the strips, volume mean)
%   eke_win      the same per window (within-window EKE): steadiness
%   eke_tw       per-window terms of eke_shelf: eke_win(n) + the shelf mean of
%                1/2 |u_n - ubar|^2 (u_n the window mean, ubar the span mean), so
%                mean(eke_tw) = eke_shelf; their scatter gives its error bar
%   Qoff_win     Qsb_off of each window's mean u (mSv), for Qsb_off's error bar
%   Qnet_win     Qsb_net of each window (mSv), for Qsb_net's
%   ub           rms near-bottom speed over the ridge's upstream flank
%                (x from the cape tip to the shoal's end, y0 - 2 sigma .. y0)
%   Cd           (kappa / ln(z1/z0))^2, z1 half the bottom cell; 0 with free slip
%   PsiE         bottom Ekman transport Cd ub^2 / f (m^2/s)
%   QEk          Ekman transport tau L / (rho0 f) over the coast between the
%                strips (mSv; > 0 offshore)
% Bottom cell of each column (maps, NaN on land; for the eddy energy lost to drag):
%   eke_b   EKE in the bottom wet cell (m^2/s^2)
%   sb      rms speed there, sqrt(<uu> + <vv>), mean flow and eddies (m/s)

r = ps_run(c, label);
cf = fullfile(c.cache, [label '.mat']);
if ~c.refresh && isfile(cf)
    S = load(cf, 'F');
    if isfield(S.F, 'stamp') && S.F.stamp == r.stamp && isequal(S.F.span, c.span) ...
            && S.F.Xmax == c.Xmax && S.F.strip == c.strip && isfield(S.F, 'Psi_y') && isfield(S.F, 'Psi_b') && isfield(S.F, 'Uoff')   % older cache: rebuilt (these need u in 3-D)
        F = S.F;
        if ~isfield(F, 'sig_ax')                    % older cache: add the density section
            F = sig_ax_(F, r); save(cf, 'F', '-v7.3');
        end
        if ~isfield(F, 'u_s')                       % older cache: add the surface u
            F = us_read_(F, r); save(cf, 'F', '-v7.3');
        end
        if ~isfield(F, 'eke_b')                     % older cache: add the bottom-cell fields
            F = bottom_read_(F, r); save(cf, 'F', '-v7.3');
        end
        if ~isfield(F, 'sig_y') || ~isfield(F, 'sig_b')   % older cache: add the alongshore-mean densities
            F = sig_y_(F, r); save(cf, 'F', '-v7.3');
        end
        if ~isfield(F, 'eke_tw') || ~isfield(F, 'Qnet_win')   % older cache: add the per-window terms
            F = win_(F, r); save(cf, 'F', '-v7.3');
        end
        F.r = r; return;
    end
end
fprintf('ps_fields: %s (days %g-%g, %d windows) ... ', label, r.days, numel(r.use)); t0 = tic;

f = r.favg; nx = r.nx; ny = numel(r.y); nz = numel(r.z);
nu = pick_(f, {'u_c', 'u'}); nv = pick_(f, {'v_c', 'v'}); nw = pick_(f, {'w_c', 'w'});
rd = @(name, m) double(ncread(f, name, [1 1 1 m], [nx ny nz 1]));
z3 = zeros(nx, ny, nz);
u = z3; v = z3; w = z3; uu = z3; vv = z3; T = z3;
dz3 = reshape(r.dz, 1, 1, []);
nwin = numel(r.use); eke_win = nan(nwin, 1);
for n = 1:nwin
    m = r.use(n);
    a.u = rd(nu, m); a.v = rd(nv, m); a.uu = rd('uu', m); a.vv = rd('vv', m); a.T = rd('T', m);
    u = u + a.u / nwin; v = v + a.v / nwin; uu = uu + a.uu / nwin; vv = vv + a.vv / nwin; T = T + a.T / nwin;
    w = w + rd(nw, m) / nwin;
    e = 0.5 * max(a.uu - a.u .^ 2 + a.vv - a.v .^ 2, 0);
    sh = shelf_(r, a.T ~= 0);
    eke_win(n) = sum(e .* dz3 .* sh, 'all') / sum(dz3 .* sh, 'all');
end
wet = T ~= 0;
u(~wet) = 0; v(~wet) = 0; w(~wet) = 0;

F = struct('label', label, 'stamp', r.stamp, 'span', c.span, 'Xmax', c.Xmax, 'strip', c.strip);
F.x = r.x(1:nx); F.y = r.y; F.z = r.z; F.dz = r.dz;
F.h = sum(wet .* dz3, 3);
land = F.h <= 0;
F.U = sum(u .* dz3, 3); F.V = sum(v .* dz3, 3); F.Uoff = sum(max(u, 0) .* dz3, 3);
F.ubar = F.U ./ F.h; F.ubar(land) = NaN;
F.psi = cumsum(F.V, 1) * r.dx; F.psi(land) = NaN;
E = 0.5 * max(uu - u .^ 2 + vv - v .^ 2, 0); E(~wet) = 0;
F.eke_s = E(:, :, nz); F.eke_s(~wet(:, :, nz)) = NaN;
F.eke_bar = sum(E .* dz3, 3) ./ F.h; F.eke_bar(land) = NaN;
sh = shelf_(r, wet);
F.eke_shelf = sum(E .* dz3 .* sh, 'all') / sum(dz3 .* sh, 'all');
F.eke_win = eke_win;
F.T_s = T(:, :, nz); F.T_s(~wet(:, :, nz)) = NaN;
F.u_s = u(:, :, nz); F.u_s(~wet(:, :, nz)) = NaN;
F.dT_s = F.T_s - F.T_s(:, r.jin);

% shoal-axis section
F.u_ax = squeeze(u(:, r.j0, :)); F.w_ax = squeeze(w(:, r.j0, :));
F.T_ax = squeeze(T(:, r.j0, :)); F.wet_ax = squeeze(wet(:, r.j0, :));
F.T_ax(~F.wet_ax) = NaN;
up = F.u_ax - (F.U(:, r.j0) ./ max(F.h(:, r.j0), eps)) .* F.wet_ax;     % u minus its depth mean
F.Psi_ax = -cumsum(up .* r.dz', 2); F.Psi_ax(~F.wet_ax) = NaN;
[F.Psi_y, F.wet_y] = merid_(u, wet, r.ja, r);
F.psi_band = 5e3; [F.Psi_b, F.wet_b] = merid_(u, wet, band_(r, F), r);

% shelf-break export, cell by cell
q = squeeze(u(r.ixl, r.ja, :)) .* r.dz' * r.dy;                      % (ny_a, nz) m^3/s
F.Qsb_off = sum(q(q > 0)) / 1e3;  F.Qsb_on = sum(q(q < 0)) / 1e3;  F.Qsb_net = sum(q(:)) / 1e3;

% flank gates and the upstream inflow
jf = find(r.y >= r.y0 - r.b & r.y <= r.y0);
iX = find(F.x <= 65e3);
F.X = F.x(iX);
F.Qoff = sum(F.U(iX, jf), 2) * r.dy / 1e3;
qi = sum(squeeze(v(:, r.jin, :)) .* r.dz', 2) * r.dx;                % per column, m^3/s
qo = sum(squeeze(v(:, r.jout, :)) .* r.dz', 2) * r.dx;
cq = cumsum(qi) - 0.5 * qi;
F.Qup = cq(iX) / 1e3;
F.Qin = sum(qi) / 1e3; F.Qout = sum(qo) / 1e3;
[F.Qs, im] = max(F.Qoff); F.xx = F.X(im);
F.leak = F.Qup(im) - F.Qoff(im);

% near-bottom speed over the ridge's upstream flank
[~, kb] = max(wet, [], 3); kb(~any(wet, 3)) = 0;                    % bottom wet cell
Ls = max(r.Ls_km, 15) * 1e3;
reg = F.x >= r.cape_length & F.x <= r.cape_length + Ls;
regy = r.y >= r.y0 - 2 * r.sigma & r.y <= r.y0;
[I, J] = ndgrid(find(reg), find(regy));
K = kb(sub2ind([nx ny], I(:), J(:))); ok = K > 0;
ind = sub2ind([nx ny nz], I(ok), J(ok), K(ok));
s2 = uu(ind) + vv(ind); dzb = r.dz(K(ok));
F.ub = sqrt(mean(s2));
if r.free_slip, F.Cd = 0; else, F.Cd = (c.kappa / log(0.5 * mean(dzb) / r.z0)) ^ 2; end
F.PsiE = F.Cd * F.ub ^ 2 / c.f;
F.QEk = r.tau * (r.Ly - 2 * c.strip * 1e3) / (c.rho0 * c.f) / 1e3;
[F.eke_b, F.sb] = bottom_(u, v, uu, vv, wet);
F = sig_ax_(F, r);
F = sig_y_(F, r);
F = win_(F, r);
save(cf, 'F', '-v7.3');
F.r = r;
fprintf('%.0f s\n', toc(t0));
end

% ═════════════════════════════════════════════════════════════════════════
function F = win_(F, r)
% per-window terms of eke_shelf, Qsb_off and Qsb_net (F.eke_tw, F.Qoff_win, F.Qnet_win), for error bars:
% the span's EKE is the mean over the windows of (the window's own EKE + 1/2 |u_n - ubar|^2)
f = r.favg; ny = numel(r.y); nz = numel(r.z); nw = numel(r.use);
nc = max(find(r.x < r.x_line, 1, 'last'), r.ixl);     % columns 1 .. the gate
nu = pick_(f, {'u_c', 'u'}); nv = pick_(f, {'v_c', 'v'});
rd = @(name, m) single(ncread(f, name, [1 1 1 m], [nc ny nz 1]));
U = zeros(nc, ny, nz, nw, 'single'); V = U; wet = false(nc, ny, nz);
for n = 1:nw
    m = r.use(n); U(:, :, :, n) = rd(nu, m); V(:, :, :, n) = rd(nv, m);
    wet = wet | rd('T', m) ~= 0;
end
ub = mean(U, 4); vb = mean(V, 4);
dz3 = reshape(r.dz, 1, 1, []);
sh = shelf_(r, wet); wv = double(dz3) .* sh; wv = wv / sum(wv, 'all');
F.eke_tw = nan(nw, 1); F.Qoff_win = nan(nw, 1); F.Qnet_win = nan(nw, 1);
for n = 1:nw
    d = 0.5 * double((U(:, :, :, n) - ub) .^ 2 + (V(:, :, :, n) - vb) .^ 2);
    F.eke_tw(n) = F.eke_win(n) + sum(d .* wv, 'all');
    a = double(squeeze(U(r.ixl, r.ja, :, n))); a(~squeeze(wet(r.ixl, r.ja, :))) = 0;
    q = a .* r.dz' * r.dy; F.Qoff_win(n) = sum(q(q > 0)) / 1e3; F.Qnet_win(n) = sum(q(:)) / 1e3;
end
end

function m = shelf_(r, wet)
% the shelf box: x < x_line, between the strips, wet
nx = size(wet, 1);
mx = r.x(1:nx) < r.x_line;
my = false(numel(r.y), 1); my(r.ja) = true;
m = wet & mx & my';
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('none of {%s} in %s', strjoin(names, ', '), f);
end

function [eb, sb] = bottom_(u, v, uu, vv, wet)
% EKE and rms speed in the bottom wet cell of each column
[nx, ny, nz] = size(wet);
[~, kb] = max(wet, [], 3); dry = ~any(wet, 3);
ind = sub2ind([nx ny nz], repmat((1:nx)', 1, ny), repmat(1:ny, nx, 1), kb);
eb = 0.5 * max(uu(ind) - u(ind) .^ 2 + vv(ind) - v(ind) .^ 2, 0);
sb = sqrt(max(uu(ind) + vv(ind), 0));
eb(dry) = NaN; sb(dry) = NaN;
end

function F = us_read_(F, r)
% the time-mean u in the top cell, for a cache made before it was added
nx = numel(F.x); ny = numel(F.y); nz = numel(F.z); f = r.favg; nu = pick_(f, {'u_c', 'u'});
us = zeros(nx, ny); Ts = zeros(nx, ny); nw = numel(r.use);
for m = r.use(:)'
    us = us + double(ncread(f, nu, [1 1 nz m], [nx ny 1 1])) / nw;
    Ts = Ts + double(ncread(f, 'T', [1 1 nz m], [nx ny 1 1])) / nw;
end
us(Ts == 0) = NaN; F.u_s = us;
end

function F = bottom_read_(F, r)
% the bottom-cell fields for a cache made before they were added: the span's
% windows read again (u, v, uu, vv, T), the means as in the full build
fprintf('ps_fields: %s, adding the bottom-cell fields ... ', F.label); t0 = tic;
nx = numel(F.x); ny = numel(F.y); nz = numel(F.z); f = r.favg;
nu = pick_(f, {'u_c', 'u'}); nv = pick_(f, {'v_c', 'v'});
rd = @(name, m) double(ncread(f, name, [1 1 1 m], [nx ny nz 1]));
z3 = zeros(nx, ny, nz); u = z3; v = z3; uu = z3; vv = z3; T = z3; nw = numel(r.use);
for m = r.use(:)'
    u = u + rd(nu, m) / nw; v = v + rd(nv, m) / nw; uu = uu + rd('uu', m) / nw; vv = vv + rd('vv', m) / nw;
    T = T + rd('T', m) / nw;
end
[F.eke_b, F.sb] = bottom_(u, v, uu, vv, T ~= 0);
fprintf('%.0f s\n', toc(t0));
end

function F = sig_ax_(F, r)
% time-mean salinity on the shoal axis over the span's windows, then sigma_0
% as vishoals_still draws its isopycnals (S practical, T in situ, TEOS-10,
% lat 35.248 N); a linear EOS where GSW is not on the path
nx = numel(F.x); nz = numel(F.z); Sx = zeros(nx, nz);
for m = r.use(:)'
    Sx = Sx + squeeze(double(ncread(r.favg, 'S', [1 r.j0 1 m], [nx 1 nz 1]))) / numel(r.use);
end
T = F.T_ax; Sx(~F.wet_ax) = NaN;
if exist('gsw_sigma0', 'file')
    lat = 35.248; p = repmat(gsw_p_from_z(F.z(:)', lat), nx, 1);
    SA = gsw_SA_from_SP(Sx, p, 0, lat); CT = gsw_CT_from_t(SA, T, p);
    F.sig_ax = gsw_sigma0(SA, CT);
else
    F.sig_ax = 1027 * (1 - 1.7e-4 * (T - 10) + 7.6e-4 * (Sx - 35)) - 1000;
end
F.sig_ax(~F.wet_ax) = NaN;
end

function [P, wy] = merid_(u, wet, rows, r)
% int_z^0 int u dy dz' over the rows (m^3/s), from the surface down (z ascending)
Uy = squeeze(sum(u(:, rows, :), 2)) * r.dy .* r.dz';               % (nx, nz) m^3/s per cell
wy = squeeze(any(wet(:, rows, :), 2));
P = flip(cumsum(flip(Uy, 2), 2), 2); P(~wy) = NaN;
end

function jb = band_(r, F)
jb = find(abs(r.y - r.y0) <= F.psi_band);
end

function F = sig_y_(F, r)
% the alongshore-mean densities: between the strips (sig_y) and over the
% shoal band (sig_b)
if ~isfield(F, 'psi_band'), F.psi_band = 5e3; end
F.sig_y = sig_rows_(F, r, r.ja);
F.sig_b = sig_rows_(F, r, band_(r, F));
end

function sg = sig_rows_(F, r, rows)
% time-mean T and S averaged along y over the wet rows (contiguous), then
% sigma_0 as sig_ax_: the density under the meridional overturning
nx = numel(F.x); nz = numel(F.z); ja = rows(:)'; nj = numel(ja);
Ts = zeros(nx, nz); Ss = zeros(nx, nz); n = zeros(nx, nz);
for m = r.use(:)'
    T = double(ncread(r.favg, 'T', [1 ja(1) 1 m], [nx nj nz 1]));
    Sa = double(ncread(r.favg, 'S', [1 ja(1) 1 m], [nx nj nz 1]));
    w = T ~= 0;
    Ts = Ts + squeeze(sum(T .* w, 2)); Ss = Ss + squeeze(sum(Sa .* w, 2)); n = n + squeeze(sum(w, 2));
end
wy = n > 0; T = Ts ./ max(n, 1); Sx = Ss ./ max(n, 1); T(~wy) = NaN; Sx(~wy) = NaN;
if exist('gsw_sigma0', 'file')
    lat = 35.248; p = repmat(gsw_p_from_z(F.z(:)', lat), nx, 1);
    SA = gsw_SA_from_SP(Sx, p, 0, lat); CT = gsw_CT_from_t(SA, T, p);
    sg = gsw_sigma0(SA, CT);
else
    sg = 1027 * (1 - 1.7e-4 * (T - 10) + 7.6e-4 * (Sx - 35)) - 1000;
end
sg(~wy) = NaN;
end
