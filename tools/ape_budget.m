function T = ape_budget(runs, varargin)
% T = ape_budget(runs, ...)
%
% Where is the shelf's available potential energy made, and where does it go?
% The budget of the APE of the time-mean state, by zone along the coast, on
% the shelf, from time_avg_3d_*.nc. The shelf: columns shallower than
% 'shelf_depth' (default |Zsh| + 5 m) inshore of x = jet_xs. Along most of
% the coast the shelf break is well inshore of jet_xs (the coast recedes
% from the cape), so x < jet_xs alone would take in deep offshore water.
%
% REFERENCE STATE. The initial profile b0(z) (first snapshot of midy_*.nc,
% the deepest column): the runs start horizontally uniform, so every joule of
% APE here was made by the flow. Buoyancy b = g (alpha T - beta S), the
% model's linear equation of state.
%
% APE DENSITY. The exact local form (Holliday & McIntyre 1981), no N^2
% division, valid at any displacement:
%     E(b, z) = int_{z_r}^{z} (b0(z') - b) dz' >= 0,   b0(z_r) = b
% z_r is the parcel's reference height; water lighter (denser) than any
% initial water has z_r at the surface (floor), where sorting puts it.
%
% THE BUDGET of the mean-state APE, Ebar = E(bbar, z), integrated over a
% zone of the shelf box, per unit alongshore length (m^4/s^3; x rho0 for W/m):
%     dAPE/dt = G + A + X + M
%   G   mean conversion, -int wbar b' dV, b' = bbar - b0(z): the time-mean
%       flow lifting dense water (or sinking light). > 0 makes APE.
%   A   advection of Ebar by the mean flow, -int div(ubar Ebar) dV over the
%       zone's shelf cells: what the mean flow carries in, less what it
%       carries out, through every face (south, north, the shelf edge).
%   X   exchange with the eddies, int (z - z_r) div<u'b'> dV: the eddy
%       buoyancy flux reshaping bbar. < 0: eddies take APE from the mean
%       state (baroclinic release).
%   M   mixing and everything the others miss: the residual.
%   dAPE/dt from the first and last 10-day records of the window.
% Also, not part of the sum:
%   wb  int <w'b'> dV: the eddy buoyancy flux, APE to EKE (> 0: release).
%   PsiE  bottom Ekman transport, onshore for northward flow:
%         C_d |u_b| v_b / f per unit length, |u_b| the rms near-bottom speed
%         (eddies included), C_d = (kappa / ln(z1/z0))^2 at the bottom cell,
%         tapered offshore as the model does with offshore_free_slip; mean
%         over the zone's shelf columns, times the zone length (mSv).
%   dz_lift  sqrt(2 G / (PsiE N0^2)): the lift that would make G from PsiE.
%         If bottom Ekman transport makes the APE, it is set by geometry and
%         should not vary much between runs.
%   tau_res  APE / G (days), against tau_flush = zone length / v0.
%
% ZONES, as in cape_transport.m (the cape's half-base b; strips excluded):
%     upstream   strip .. y0 - b,   cape S  y0 - b .. y0,
%     cape N     y0 .. y0 + b,      lee     y0 + b .. Ly - strip
%
% CAVEATS. This is the APE of the mean state. The eddies' own APE needs
% <b'^2>, which the output does not hold. The divergences in A and X are
% centred differences of cell-centre fields with zero flux into land, so M
% collects discretization error as well as mixing: read it as the residual,
% not a measurement.
%
%   ape_budget({'preprod_test1_bathy/PT1B_Zs0_L20', 'preprod_test1_bathy/PT1B_cape'})
%   ape_budget({'RG_free_shoal'; 'RG_z4_shoal'; 'RG_z3_shoal'; 'RG_z2_shoal'}, ...
%              'z0', [0 2.5e-4 2.5e-3 2.5e-2])
%
% runs: an N x 2 cell of {with shoal, cape only} pairs (prints the
% differences too), or a 1-D cell. Labels, cluster/label, folders or paths.
% Options:
%   'z0'      bottom roughness (m), one value or one per run; 0 = free slip.
%             Default: the metadata's z0 (runs from 2026-12-09 on), else 2.5e-4.
%   'last'    days at the end averaged (default 30)
%   'strip'   y strips left out at each end, km (default 20)
%   'x_line'  the box's offshore limit, km (default jet_xs)
%   'shelf_depth'  deepest column counted as shelf, m (default |Zsh| + 5)
%   'root', 'name', 'outdir' (default the repo's plots/)
% Writes <outdir>/ape_budget_<name>.png: per run, the depth-integrated G
% over the shelf (where APE is made) and the budget by zone.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'z0', []);
addParameter(ip, 'last', 30);
addParameter(ip, 'strip', 20);
addParameter(ip, 'x_line', []);
addParameter(ip, 'shelf_depth', []);
addParameter(ip, 'name', '');
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if isvector(runs) && size(runs, 2) ~= 2, runs = runs(:); end
paired = size(runs, 2) == 2;
rl = runs'; rl = rl(:);                        % pair by pair: shoal, cape, ...
nr = numel(rl);
z0 = o.z0;
if ~isempty(z0) && isscalar(z0), z0 = repmat(z0, nr, 1); end
if ~isempty(z0) && numel(z0) ~= nr, error('ape_budget: ''z0'' needs one value or one per run (%d)', nr); end

R = cell(nr, 1);
for k = 1:nr
    zk = []; if ~isempty(z0), zk = z0(k); end
    t0 = tic;
    fprintf('ape_budget: run %d of %d, %s ... ', k, nr, rl{k});
    R{k} = one_run_(find_run_(rl{k}, o.root), o, zk);
    fprintf('%.0f s\n', toc(t0));
end
labels = cellfun(@(r) r.label, R, 'UniformOutput', false);
if isempty(o.name), o.name = strjoin(labels, '_'); end

% ── tables ───────────────────────────────────────────────────────────────
zn = {'upstream', 'cape S', 'cape N', 'lee', 'all'};
r1 = R{1};
fprintf(['\nAPE budget of the mean state, shelf (columns shallower than %.0f m, x < %.1f km), last %g days.\n' ...
         'Zones (km): upstream %g-%g, cape S %g-%g, cape N %g-%g, lee %g-%g.\n' ...
         'Per unit alongshore length: APE in m^4/s^2, terms in 1e-6 m^4/s^3 (x rho0 = uW/m).\n'], ...
        r1.hshelf, r1.x_line / 1e3, o.last, r1.zones([1 2 2 3 3 4 4 5]) / 1e3);
rows = {};
for k = 1:nr
    r = R{k};
    fprintf('\n%s  (z0 %s, C_d at the bottom cell %.2g, days %.0f-%.0f)\n', r.label, z0str_(r.z0), r.Cd_med, r.days);
    fprintf('  %-9s %9s | %8s %8s %8s %8s %8s | %8s | %7s %7s | %6s %6s\n', 'zone', 'APE', 'G', 'A', 'X', 'M', ...
            'dAPE/dt', 'wb', 'PsiE', 'dz_lift', 'tauR', 'tauF');
    for z = 1:5
        s = r.Z(z);
        fprintf('  %-9s %9.4g | %8.3g %8.3g %8.3g %8.3g %8.3g | %8.3g | %7.2f %7.2f | %6.1f %6.1f\n', zn{z}, s.APE, ...
                1e6 * [s.G, s.A, s.X, s.M, s.tend, s.wb], 1e3 * s.PsiE / 1e6, s.dz_lift, s.tau_res, s.tau_flush);
        rows(end + 1, :) = {r.label, zn{z}, s.APE, s.G, s.A, s.X, s.M, s.tend, s.wb, s.PsiE / 1e6 * 1e3, s.dz_lift, s.tau_res, s.tau_flush}; %#ok<AGROW>
    end
end
T = cell2table(rows, 'VariableNames', {'run', 'zone', 'APE', 'G', 'A', 'X', 'M', 'dAPEdt', 'wb', 'PsiE_mSv', 'dz_lift', 'tau_res_d', 'tau_flush_d'});
fprintf(['\nG: mean flow lifting dense water (> 0 makes APE). A: carried in/out by the mean flow. X: to (< 0) or from\n' ...
         'the eddies. M: residual (mixing and discretization). wb: eddy buoyancy flux, APE -> EKE (> 0).\n' ...
         'PsiE: bottom Ekman transport onshore (mSv). dz_lift = sqrt(2G/(PsiE N0^2)) (m). tauR = APE/G, tauF = length/v0 (days).\n']);
if paired
    fprintf('\nShoal minus cape, per zone (APE m^4/s^2; G, X in 1e-6 m^4/s^3):\n');
    fprintf('  %-28s %-9s %9s %9s %9s\n', 'shoal', 'zone', 'dAPE', 'dG', 'dX');
    for p = 1:size(runs, 1)
        a = R{2 * p - 1}; b = R{2 * p};
        for z = 1:5
            fprintf('  %-28s %-9s %9.4g %9.3g %9.3g\n', a.label, zn{z}, a.Z(z).APE - b.Z(z).APE, ...
                    1e6 * (a.Z(z).G - b.Z(z).G), 1e6 * (a.Z(z).X - b.Z(z).X));
        end
    end
end

% ── figure ───────────────────────────────────────────────────────────────
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 380 * nr 980]);
tl = tiledlayout(f, 2, nr, 'TileSpacing', 'compact', 'Padding', 'compact');
gl = max(cellfun(@(r) prctile(abs(r.Gmap(:)), 99), R)); if ~(gl > 0), gl = 1; end
for k = 1:nr
    r = R{k}; ax = nexttile(tl, k);
    imagesc(ax, r.x / 1e3, r.y / 1e3, r.Gmap'); set(ax, 'YDir', 'normal'); axis(ax, 'image');
    clim(ax, [-1 1] * gl); colormap(ax, redblue_());
    hold(ax, 'on'); for zb = r.zones(2:4), yline(ax, zb / 1e3, 'k:'); end
    contour(ax, r.x / 1e3, r.y / 1e3, double(r.shelf'), [0.5 0.5], 'k-', 'LineWidth', 0.8);
    title(ax, {strrep(r.label, '_', '\_'), 'G = -\int w b'' dz (m^3/s^3); black: shelf edge'}); xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)');
    if k == nr, colorbar(ax); end
    ax = nexttile(tl, nr + k);
    M = 1e6 * [[r.Z(1:4).G]; [r.Z(1:4).A]; [r.Z(1:4).X]; [r.Z(1:4).M]; [r.Z(1:4).tend]]';
    bar(ax, categorical(zn(1:4), zn(1:4)), M); hold(ax, 'on');
    plot(ax, categorical(zn(1:4), zn(1:4)), 1e6 * [r.Z(1:4).wb], 'kd', 'MarkerFaceColor', 'k');
    grid(ax, 'on'); ylabel(ax, '1e-6 m^4/s^3 per m of coast');
    title(ax, 'APE budget by zone');
    if k == 1, legend(ax, {'G mean', 'A advection', 'X eddies', 'M residual', 'dAPE/dt', 'wb (APE\rightarrowEKE)'}, 'Location', 'best'); end
end
title(tl, sprintf('APE budget of the mean state, shelf (shallower than %.0f m, x < %.1f km), last %g days', r1.hshelf, r1.x_line / 1e3, o.last));
if ~isfolder(o.outdir), mkdir(o.outdir); end
png = fullfile(char(java.io.File(o.outdir).getCanonicalPath()), ['ape_budget_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 110); close(f);
fprintf('Wrote %s\n', png);
end

% ═════════════════════════════════════════════════════════════════════════
function r = one_run_(d, o, z0)
[~, folder] = fileparts(d);
r.label = regexprep(folder, '^sweep_\d+_', '');
favg = dir(fullfile(d, 'time_avg_3d_*.nc')); fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
fmid = dir(fullfile(d, 'midy_*.nc'));
if isempty(favg) || isempty(fmeta), error('ape_budget: %s needs time_avg_3d_*.nc and sweep_metadata_*.nc', d); end
favg = fullfile(d, favg(1).name); fm = fullfile(d, fmeta(1).name);
g = 9.81; kap = 0.4;
f0 = 2 * (2 * pi / 86400) * sin(deg2rad(35.2480));
aT = gatt_(fm, 'front_alpha', 1.67e-4); bS = gatt_(fm, 'front_beta', 7.80e-4);
buoy = @(T, S) g * (aT * T - bS * S);

% ── geometry and zones (as cape_transport) ───────────────────────────────
r.v0 = gatt_(fm, 'v0', 0.075);
r.Ly = gatt_(fm, 'Ly', NaN);
r.y0 = gatt_(fm, 'shoal_y0', r.Ly / 2);
cape = gatt_(fm, 'cape_length', 0); sigma = gatt_(fm, 'sigma', 4600);
Zsh = gatt_(fm, 'Zsh', -25);
r.x_line = gatt_(fm, 'jet_xs', 47.5e3); if ~isempty(o.x_line), r.x_line = o.x_line * 1e3; end
bh = cape / tand(gatt_(fm, 'cape_angle', 45)); if bh <= 0, bh = 2 * sigma; end
if isempty(z0), z0 = gatt_(fm, 'z0', 2.5e-4); if gatt_(fm, 'free_slip', 0) == 1, z0 = 0; end, end
r.z0 = z0;
ofs = gatt_(fm, 'offshore_free_slip', 0) == 1;
r.hshelf = abs(Zsh) + 5; if ~isempty(o.shelf_depth), r.hshelf = o.shelf_depth; end

x = double(rd_(favg, {'x_caa', 'xC', 'xc'})); y = double(rd_(favg, {'y_aca', 'yC', 'yc'}));
z = double(rd_(favg, {'z_aac', 'zC', 'zc'})); z = z(:);
dz = double(rd_(favg, {'Δz_aac'}, [])); if isempty(dz), dz = gradient(z); end; dz = dz(:);
dx = x(2) - x(1); dy = y(2) - y(1);
if isnan(r.Ly), r.Ly = max(y) + dy / 2; r.y0 = r.Ly / 2; end
s = o.strip * 1e3;
r.zones = [s, r.y0 - bh, r.y0, r.y0 + bh, r.Ly - s];
ix = find(x < r.x_line); nxr = ix(end) + 1;          % one column past x_line, for the divergences
jy = find(y >= r.zones(1) & y <= r.zones(5)); ny = numel(jy);
nz = numel(z);
xs = x(1:nxr); ys = y(jy);
ta = double(ncread(favg, 'time')); td = ta / 86400;
use = find(ta > 0 & td >= td(end) - o.last + 1e-6); if isempty(use), use = numel(ta); end
r.days = [td(use(1)) - 10, td(use(end))];

% ── reference profile b0(z): the initial state ───────────────────────────
b0 = ref_profile_(fmid, d, favg, z, buoy, nz);
[Ef, zrf] = ape_density_(z, dz, b0);
N0sq = gradient(b0, z); N0sq = median(N0sq(z >= Zsh & N0sq > 0));

% ── window means ─────────────────────────────────────────────────────────
nm = @(c) pick_(favg, c);
vars = {nm({'u_c', 'u'}), nm({'v_c', 'v'}), nm({'w_c', 'w'}), 'T', 'S', 'uT', 'uS', 'vT', 'vS', 'wT', 'wS', 'uu', 'vv'};
acc = cell(numel(vars), 1); for q = 1:numel(vars), acc{q} = zeros(nxr, ny, nz); end
APEr = nan(numel(use), 5);
for n = 1:numel(use)
    for q = 1:numel(vars)
        a = double(ncread(favg, vars{q}, [1 jy(1) 1 use(n)], [nxr ny nz 1]));
        acc{q} = acc{q} + a / numel(use);
        if q == 4, Tn = a; elseif q == 5, Sn = a; end
    end
    if numel(use) > 1 && (n == 1 || n == numel(use))   % the tendency needs only the ends
        wetn = Tn ~= 0;
        En = Ef(buoy(Tn, Sn), reshape(z, 1, 1, [])) .* wetn;
        APEr(n, :) = zone_sum_(En(1:nxr - 1, :, :) .* shelf_mask_(wetn, dz, r.hshelf, nxr), dz, dx, dy, ys, r.zones);
    end
end
[u, v, w, Tm, Sm, uT, uS, vT, vS, wT, wS, uu, vv] = acc{:};
wet = Tm ~= 0;
b = buoy(Tm, Sm);
zz = reshape(z, 1, 1, []);
bp = (b - reshape(b0, 1, 1, [])) .* wet;
zr = zrf(b);
E = Ef(b, zz, zr) .* wet;
% eddy buoyancy fluxes over the window: <ub> - ubar bbar
Fu = (buoy(uT, uS) - u .* b) .* wet;
Fv = (buoy(vT, vS) - v .* b) .* wet;
Fw = (buoy(wT, wS) - w .* b) .* wet;
divF = gradient_(Fu, dx, 1) + gradient_(Fv, dy, 2) + gradient_z_(Fw, z);
divF(~wet) = 0;

sh = 1:nxr - 1;                                       % x < x_line
msk = shelf_mask_(wet, dz, r.hshelf, nxr);            % shelf cells, nxr-1 x ny x nz
Gc = -w .* bp .* wet;
Xc = (zz - zr) .* divF .* wet; Xc(~isfinite(Xc)) = 0;
% mean advection: -div(ubar Ebar), centred, no flux into land
divA = gradient_(u .* E, dx, 1) + gradient_(v .* E, dy, 2) + gradient_z_(w .* E, z);
Ac = -divA .* wet;
r.x = xs(sh); r.y = ys;
r.Gmap = sum(Gc(sh, :, :) .* reshape(dz, 1, 1, []), 3);
r.shelf = any(msk, 3);

Gz = zone_sum_(Gc(sh, :, :) .* msk, dz, dx, dy, ys, r.zones);
Xz = zone_sum_(Xc(sh, :, :) .* msk, dz, dx, dy, ys, r.zones);
Wz = zone_sum_(Fw(sh, :, :) .* msk, dz, dx, dy, ys, r.zones);
Pz = zone_sum_(E(sh, :, :) .* msk, dz, dx, dy, ys, r.zones);
Az = zone_sum_(Ac(sh, :, :) .* msk, dz, dx, dy, ys, r.zones);

% ── bottom Ekman transport ───────────────────────────────────────────────
% the lowest wet cell of each column
[~, kup] = sort(z, 'ascend');
ws = wet(sh, :, kup);
[anyw, kk] = max(ws, [], 3);                          % first wet level from the bottom
kb = kup(kk);
Hc = sum(wet(sh, :, :) .* reshape(dz, 1, 1, []), 3);
lin = sub2ind([numel(sh) ny nz], repmat((1:numel(sh))', 1, ny), repmat(1:ny, numel(sh), 1), kb);
if z0 > 0, Cdc = (kap ./ log(0.5 * dz(kb) / z0)) .^ 2; else, Cdc = zeros(size(kb)); end
if ofs, Cdc = Cdc .* min(max((abs(Zsh) + 15 - Hc) / 10, 0), 1); end
Cdc(~anyw) = NaN;
uus = uu(sh, :, :); vvs = vv(sh, :, :); vs = v(sh, :, :);
ub = sqrt(max(uus(lin) + vvs(lin), 0));
PsiE_col = Cdc .* ub .* vs(lin) / f0;                 % m^2/s, onshore for v > 0
PsiE_col(~anyw) = 0;
r.Cd_med = median(Cdc(Cdc > 0), 'omitnan'); if isempty(r.Cd_med) || isnan(r.Cd_med), r.Cd_med = 0; end
wetc = r.shelf;

% ── per zone ─────────────────────────────────────────────────────────────
dt = (td(use(end)) - td(use(1))) * 86400;
for k = 1:5
    if k < 5
        jj = ys >= r.zones(k) & ys < r.zones(k + 1);
        if k == 4, jj = ys >= r.zones(k) & ys <= r.zones(k + 1); end
    else
        jj = true(size(ys));
    end
    Lz = nnz(jj) * dy;
    sz.APE = Pz(k) / Lz;
    sz.G = Gz(k) / Lz; sz.A = Az(k) / Lz; sz.X = Xz(k) / Lz; sz.wb = Wz(k) / Lz;
    if numel(use) > 1, sz.tend = (APEr(end, k) - APEr(1, k)) / dt / Lz; else, sz.tend = NaN; end
    sz.M = sz.tend - (sz.G + sz.A + sz.X); if isnan(sz.tend), sz.M = -(sz.G + sz.A + sz.X); end
    pe = PsiE_col(:, jj); sz.PsiE = mean(pe(wetc(:, jj))) * Lz;                     % m^3/s
    if sz.G > 0 && sz.PsiE > 0, sz.dz_lift = sqrt(2 * sz.G * Lz / (sz.PsiE * N0sq)); else, sz.dz_lift = NaN; end
    sz.tau_res = sz.APE / sz.G / 86400; if sz.G <= 0, sz.tau_res = NaN; end
    sz.tau_flush = Lz / r.v0 / 86400;
    r.Z(k) = sz;
end
end

% ── the initial profile, from the first midy snapshot (deepest column) ────
function b0 = ref_profile_(fmid, d, favg, z, buoy, nz)
if ~isempty(fmid)
    f = fullfile(d, fmid(1).name);
    T0 = squeeze(double(ncread(f, 'T', [1 1 1 1], [Inf 1 Inf 1])));
    S0 = squeeze(double(ncread(f, 'S', [1 1 1 1], [Inf 1 Inf 1])));
else
    warning('ape_budget: %s has no midy_*.nc; using the first time-average record as the reference', d);
    T0 = squeeze(double(ncread(favg, 'T', [1 1 1 1], [Inf 1 Inf 1])));
    S0 = squeeze(double(ncread(favg, 'S', [1 1 1 1], [Inf 1 Inf 1])));
end
[~, i] = max(sum(T0 ~= 0, 2));
t = T0(i, :)'; s = S0(i, :)'; ok = t ~= 0;
if numel(t) ~= nz, error('ape_budget: the midy section has %d levels, the averages %d', numel(t), nz); end
b0 = interp1(z(ok), buoy(t(ok), s(ok)), z, 'linear', 'extrap');
end

% ── local APE density E(b, z) and reference height z_r(b) ────────────────
% Over the domain only. Water lighter than any initial water has z_r at the
% surface, denser than any at the floor: where sorting would put it. (An
% extrapolated b0 would put z_r far outside the domain where b0 is nearly
% flat, as in the surface mixed layer, and E would blow up.)
function [Ef, zrf] = ape_density_(z, dz, b0)
zf = linspace(min(z) - dz(1) / 2, max(z) + dz(end) / 2, 20001)';
if z(1) > z(end), zf = linspace(min(z) - dz(end) / 2, max(z) + dz(1) / 2, 20001)'; end
bf = interp1(z, b0, zf, 'linear', 'extrap');
bf = cummax(bf);                                        % a stable reference
bf = bf + (0:numel(bf) - 1)' * 1e-12 * max(abs(bf));    % strictly increasing
Bf = cumtrapz(zf, bf);
zrf = @(b) interp1(bf, zf, min(max(b, bf(1)), bf(end)));
Bz = @(zq) interp1(zf, Bf, zq, 'linear', 'extrap');
Ef = @(b, zq, varargin) ape_e_(b, zq, zrf, Bz, varargin{:});
end

% shelf cells: wet, x < x_line, in columns no deeper than hshelf
function m = shelf_mask_(wet, dz, hshelf, nxr)
H = sum(wet(1:nxr - 1, :, :) .* reshape(dz, 1, 1, []), 3);
m = wet(1:nxr - 1, :, :) & (H > 0 & H <= hshelf + 1e-6);
end

function E = ape_e_(b, zq, zrf, Bz, zr)
if nargin < 5, zr = zrf(b); end
E = max((Bz(zq + 0 * b) - Bz(zr)) - b .* (zq - zr), 0);
end

function s = zone_sum_(F, dz, dx, dy, ys, zones)
col = squeeze(sum(F .* reshape(dz, 1, 1, []), 3)) * dx * dy;     % per cell column
row = sum(col, 1);
s = zeros(1, 5);
for k = 1:4
    jj = ys >= zones(k) & ys < zones(k + 1);
    if k == 4, jj = ys >= zones(k) & ys <= zones(k + 1); end
    s(k) = sum(row(jj));
end
s(5) = sum(row);
end

function g = gradient_(F, h, dim)
g = zeros(size(F));
if dim == 1
    g(2:end - 1, :, :) = (F(3:end, :, :) - F(1:end - 2, :, :)) / (2 * h);
else
    g(:, 2:end - 1, :) = (F(:, 3:end, :) - F(:, 1:end - 2, :)) / (2 * h);
end
end

function g = gradient_z_(F, z)
g = zeros(size(F));
zz = z(:);
for k = 2:numel(zz) - 1
    g(:, :, k) = (F(:, :, k + 1) - F(:, :, k - 1)) / (zz(k + 1) - zz(k - 1));
end
end

function c = redblue_()
m = 128; a = linspace(0, 1, m)';
c = [[a a ones(m, 1)]; [ones(m, 1) flipud(a) flipud(a)]];
end

function s = z0str_(z0)
if z0 == 0, s = 'free slip'; else, s = sprintf('%.2g m', z0); end
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));  c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
    name = lab;
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]); c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c), error('ape_budget: no run folder matching "%s" under %s', name, root); end
if numel(c) > 1
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('ape_budget: "%s" is ambiguous; pass cluster/run or a full path', name);
end
d = fullfile(c.folder, c.name);
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name); if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('ape_budget: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
if nargin > 2, d = default; return; end
error('ape_budget: none of {%s} in %s', strjoin(names, ', '), f);
end
