function T = offshore_waves(runs, varargin)
% T = offshore_waves(runs, ...)
%
% Are the wiggles in the offshore isopycnals real internal waves or grid-
% scale noise? In the roughness sweep the x-z section through the shoal
% (midy_*.nc, y = shoal_y0) shows the thermocline offshore of the shelf
% break broken into beads in some runs (z4, z2 with offshore free slip) and
% smooth in others (z2 with drag on the 50 m floor). A bead can be a smooth
% wave several km long, or a contour zigzagging from one column to the next
% (wavelength 2 dx = 500 m at dx = 250 m), which a plot renders as a thick
% black stroke. The spectrum along x tells them apart.
%
% WHAT IT MEASURES, per run, from every midy snapshot (6-hourly) over the
% last 'last' days, between x_lo and x_hi (offshore of the shelf break,
% inshore of the east sponge) and at every level in the thermocline (z_lo
% to z_hi):
%   eta      isotherm displacement, -T' / dT/dz, with T' the anomaly from a
%            straight-line fit along x and dT/dz from the window's mean
%            profile at that time. Levels where dT/dz < 'min_dTdz' (mixed
%            layer) are skipped.
%   spectrum of eta along x (Hann window), averaged over levels and times
%   eta_rms  rms displacement (m)
%   grid     share of the variance at wavelengths below 4 dx: grid scale
%            (white noise gives 50%: half the resolved wavenumbers)
%   lam_pk   wavelength of the spectral peak (km) between 4 dx and a third of
%            the window (the longest bins hold the thermocline's large-scale tilt)
% The same for w (w_rms, grid_w): grid-scale noise shows in w first.
% A spectrum that rises toward 2 dx is noise; one that peaks at a few km and
% falls off before 4 dx is resolved waves.
%
% WHICH NOISE: the vertical structure of the grid-scale w (wavelengths below
% 4 dx, the whole column from the floor to the surface):
%   w_g(z)   its rms profile. A barotropic (free-surface) mode has w growing
%            linearly from the floor to its maximum at the surface; an
%            internal mode has w ~ 0 at the surface and peaks inside.
%   surf     w_g in the top cell over its maximum: ~1 barotropic, ~0 internal
%   z_pk     depth of the maximum (m)
%   corr(z)  correlation along x of w_g(z) with w_g at z_pk. One sign through
%            the column: barotropic or mode 1; sign changes: higher modes.
%   lin      correlation of the w_g profile with the straight line from the
%            floor to the surface (1: exactly barotropic in shape)
%
% INERTIAL OR NOT: the rotary frequency spectrum of the short-scale velocity
% (u + i v high-passed along x below 'lam_hp' km, default 4: the ripples,
% not the eddies), every grid point of the window, the midy snapshots over
% the last 'last' days:
%   S_cw, S_ccw  clockwise and counter-clockwise spectra (cycles/day). A
%            near-inertial wave in the northern hemisphere turns clockwise
%            at about f (35.2 N: 1.16 cpd, 20.7 h).
%   ni       share of the short-scale velocity variance at 0.8-1.25 f,
%            clockwise
%   cw       clockwise share of all the short-scale variance (0.5: no
%            sense of rotation, as for noise or a standing pattern)
%   f_pk     frequency of the largest spectral peak, signed (- clockwise),
%            in units of f
% The snapshots are 6-hourly: frequencies up to 2 cpd (12 h) are resolved and
% anything faster (super-inertial gravity waves, grid noise oscillating at
% the time step) folds back into 0-2 cpd, so a clean clockwise peak at f is
% inertial; a flat or folded spectrum is not.
%
% runs: a cell of runs (labels, folders, cluster/label or full paths).
%   offshore_waves({'RG_z4_shoal', 'RG_z2_shoal', 'RG_z2_ofs_shoal'})
%
% Options:
%   'root'      sweep_output root (default: derecho scratch, or ../sweep_output)
%   'last'      days at the end used (default 25)
%   'x_lo'      inshore end of the window, km (default: jet_xs + 8)
%   'x_hi'      offshore end, km (default: Lx - east_sponge_width - 2, else Lx - 15)
%   'z_lo', 'z_hi'   thermocline levels used, m (default -28 and -8)
%   'min_dTdz'  smallest dT/dz kept, C/m (default 0.02)
%   'name'      figure name (default: the run labels joined)
%
% Returns a table, one row per run. Prints it; writes
% plots/offshore_waves_<name>.png: (a) the mean eta spectrum, (b) the same
% for w, (c) eta(x) at mid-thermocline in the last snapshot, (d) a 5 km zoom
% of (c) with every grid point marked, (e) the grid-scale w profile, (f) its
% correlation with the level of its maximum.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'last', 25);
addParameter(ip, 'x_lo', []);
addParameter(ip, 'x_hi', []);
addParameter(ip, 'z_lo', -28);
addParameter(ip, 'z_hi', -8);
addParameter(ip, 'min_dTdz', 0.02);
addParameter(ip, 'name', '');
addParameter(ip, 'lam_hp', 4);
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
runs = runs(:);

R = cell(size(runs));
for k = 1:numel(runs)
    R{k} = one_run_(find_run_(runs{k}, o.root), o);
end

% ── table ────────────────────────────────────────────────────────────────
lab = cellfun(@(r) r.label, R, 'UniformOutput', false);
col = @(f) cellfun(f, R);
T = table(col(@(r) r.dx), col(@(r) r.eta_rms), col(@(r) r.grid), col(@(r) r.lam_pk), ...
          col(@(r) r.w_rms), col(@(r) r.grid_w), col(@(r) r.wg_surf), col(@(r) r.wg_zpk), col(@(r) r.wg_lin), ...
          col(@(r) r.ni), col(@(r) r.cw), col(@(r) r.f_pk), col(@(r) r.nlev), col(@(r) r.nt), ...
          'RowNames', lab, 'VariableNames', {'dx_m', 'eta_rms_m', 'grid_share', 'lam_peak_km', ...
          'w_rms', 'grid_share_w', 'wg_surface_ratio', 'wg_peak_z', 'wg_linear_fit', ...
          'near_inertial_share', 'clockwise_share', 'peak_freq_over_f', 'levels', 'snapshots'});

r1 = R{1};
fprintf('\nOffshore isotherm wiggles: midy section (y = %.0f km), x = %.0f-%.0f km, z = %g to %g m, last %g days\n', ...
        r1.ysec / 1e3, r1.xw(1) / 1e3, r1.xw(2) / 1e3, o.z_lo, o.z_hi, o.last);
fprintf('%-28s %6s | %8s %8s %8s | %9s %8s | %6s %7s %5s | %6s %6s %6s | %6s %5s\n', 'run', 'dx', 'eta_rms', 'grid', 'lam_pk', ...
        'w_rms', 'grid_w', 'surf', 'z_pk', 'lin', 'ni', 'cw', 'f_pk', 'levels', 'snaps');
fprintf('%s\n', repmat('-', 1, 146));
for k = 1:numel(R)
    r = R{k};
    fprintf('%-28s %6.0f | %8.3f %7.1f%% %8.2f | %9.2e %7.1f%% | %6.2f %7.1f %5.2f | %5.0f%% %5.0f%% %+6.2f | %6d %5d\n', r.label, r.dx, r.eta_rms, ...
            100 * r.grid, r.lam_pk, r.w_rms, 100 * r.grid_w, r.wg_surf, r.wg_zpk, r.wg_lin, ...
            100 * r.ni, 100 * r.cw, r.f_pk, r.nlev, r.nt);
end
fprintf(['\neta: isotherm displacement (m), -T''/(dT/dz), T'' the anomaly from a straight-line fit along x.\n' ...
         'grid: share of the variance at wavelengths below 4 dx (white noise: 50%%). lam_pk: spectral peak (km) between 4 dx and a third of the window.\n' ...
         'A spectrum rising toward 2 dx is grid noise; a peak at a few km falling off before 4 dx is resolved waves.\n' ...
         'Grid-scale w (below 4 dx), whole column: surf = top cell / maximum (~1 barotropic, ~0 internal);\n' ...
         'z_pk = depth of its maximum (m); lin = correlation of its profile with a straight line from floor to surface.\n' ...
         'Short-scale velocity (u + i v below %g km along x), rotary spectrum in time: ni = clockwise share at 0.8-1.25 f\n' ...
         '(near-inertial); cw = clockwise share of all of it (0.5: no rotation); f_pk = largest peak / f (- clockwise).\n' ...
         '6-hourly snapshots resolve up to 2 cpd; faster motion folds back below it.\n\n'], o.lam_hp);

% ── figure ───────────────────────────────────────────────────────────────
outdir = fullfile(here, '..', 'plots');
if ~isfolder(outdir), mkdir(outdir); end
if isempty(o.name), o.name = strjoin(lab, '_'); end
pal = [0.15 0.49 0.88; 0.89 0.29 0.20; 0.20 0.63 0.17; 0.58 0.40 0.74; ...
       0.95 0.60 0.10; 0.40 0.40 0.40; 0.10 0.70 0.75; 0.85 0.35 0.65];
ink = [0.4 0.4 0.4];
f = figure('Color', 'w', 'Position', [50 50 2100 900], 'Visible', 'off');
f.Position(4) = 1300;
tl = tiledlayout(f, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, sprintf('Offshore isotherm wiggles: waves or grid noise? (x = %.0f-%.0f km, last %g days)', ...
      r1.xw(1) / 1e3, r1.xw(2) / 1e3, o.last), 'FontWeight', 'bold');

spec_panel_(nexttile(tl, 1), R, pal, ink, 'S_eta', '(a) isotherm displacement spectrum', 'S_\eta (m^2 per cycle/km)');
spec_panel_(nexttile(tl, 2), R, pal, ink, 'S_w', '(b) w spectrum', 'S_w ((m/s)^2 per cycle/km)');

ax = nexttile(tl, 3); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
for k = 1:numel(R)
    r = R{k};
    plot(ax, r.wg / max(r.wg), r.zall, '-', 'Color', pal(1 + mod(k - 1, 8), :), 'LineWidth', 1.5, ...
         'DisplayName', sprintf('%s (max %.1e m/s)', r.label, max(r.wg)));
end
H = -min(R{1}.zall) + 0.5 * abs(R{1}.zall(2) - R{1}.zall(1));
plot(ax, [0 1], [-H 0], ':', 'Color', ink, 'LineWidth', 1.2, 'DisplayName', 'barotropic shape');
xlim(ax, [0 1.05]); xlabel(ax, 'grid-scale w rms / its maximum'); ylabel(ax, 'z (m)');
title(ax, '(e) grid-scale w (< 4\Deltax) through the column');
legend(ax, 'Location', 'southeast', 'Interpreter', 'none');

ax = nexttile(tl, 4); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
for k = 1:numel(R)
    r = R{k};
    plot(ax, r.xs / 1e3, r.eta_last, '-', 'Color', pal(1 + mod(k - 1, 8), :), 'LineWidth', 1, 'DisplayName', r.label);
end
xlabel(ax, 'x (km)'); ylabel(ax, '\eta (m)');
title(ax, sprintf('(c) \\eta(x) at z = %.1f m, last snapshot', r1.z_mid));
legend(ax, 'Location', 'best', 'Interpreter', 'none');

ax = nexttile(tl, 5); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
xc = mean(r1.xw); zoom = xc + [-2.5e3 2.5e3];
for k = 1:numel(R)
    r = R{k};
    m = r.xs >= zoom(1) & r.xs <= zoom(2);
    plot(ax, r.xs(m) / 1e3, r.eta_last(m), '.-', 'Color', pal(1 + mod(k - 1, 8), :), 'LineWidth', 1, ...
         'MarkerSize', 12, 'DisplayName', r.label);
end
xlabel(ax, 'x (km)'); ylabel(ax, '\eta (m)');
title(ax, '(d) 5 km of (c), every grid point marked: a zigzag is 2\Deltax noise');

ax = nexttile(tl, 6); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
for k = 1:numel(R)
    r = R{k};
    plot(ax, r.wg_corr, r.zall, '-', 'Color', pal(1 + mod(k - 1, 8), :), 'LineWidth', 1.5, 'DisplayName', r.label);
end
plot(ax, [0 0], ylim(ax), '-', 'Color', ink, 'HandleVisibility', 'off');
xlim(ax, [-1.05 1.05]); xlabel(ax, 'correlation with the level of the maximum'); ylabel(ax, 'z (m)');
title(ax, '(f) grid-scale w: one sign through the column, or modes?');
legend(ax, 'Location', 'southwest', 'Interpreter', 'none');

ax = nexttile(tl, 7, [1 3]); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
set(ax, 'YScale', 'log');
for k = 1:numel(R)
    r = R{k}; c = pal(1 + mod(k - 1, 8), :);
    plot(ax, -r.fq / r.f0, r.S_cw, '-', 'Color', c, 'LineWidth', 1.5, 'DisplayName', [r.label ' (clockwise, left)']);
    plot(ax, r.fq / r.f0, r.S_ccw, '-', 'Color', c, 'LineWidth', 1.5, 'HandleVisibility', 'off');
end
yl = ylim(ax);
for s1 = [-1 1], plot(ax, s1 * [1 1], yl, '--', 'Color', ink, 'HandleVisibility', 'off'); end
text(ax, -1, yl(2), ' -f (inertial)', 'Color', ink, 'VerticalAlignment', 'top');
ylim(ax, yl); xlim(ax, [-1 1] * max(R{1}.fq) / R{1}.f0);
xlabel(ax, 'frequency / f  (negative: clockwise)'); ylabel(ax, 'S ((m/s)^2 per cpd)');
title(ax, sprintf('(g) rotary spectrum of the short-scale velocity (u + i v below %g km along x)', o.lam_hp));
legend(ax, 'Location', 'northeast', 'Interpreter', 'none');

png = fullfile(outdir, ['offshore_waves_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function spec_panel_(ax, R, pal, ink, fld, ttl, ylab)
hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
set(ax, 'XScale', 'log', 'YScale', 'log', 'XDir', 'reverse');
for k = 1:numel(R)
    r = R{k};
    plot(ax, r.lam / 1e3, r.(fld), '-', 'Color', pal(1 + mod(k - 1, 8), :), 'LineWidth', 1.5, ...
         'DisplayName', r.label);
end
dx = R{1}.dx;
yl = ylim(ax);
plot(ax, 2 * dx / 1e3 * [1 1], yl, ':', 'Color', ink, 'HandleVisibility', 'off');
plot(ax, 4 * dx / 1e3 * [1 1], yl, '--', 'Color', ink, 'HandleVisibility', 'off');
text(ax, 2 * dx / 1e3, yl(2), ' 2\Deltax', 'Color', ink, 'VerticalAlignment', 'top');
text(ax, 4 * dx / 1e3, yl(2), ' 4\Deltax', 'Color', ink, 'VerticalAlignment', 'top');
ylim(ax, yl);
xlabel(ax, 'wavelength (km)'); ylabel(ax, ylab); title(ax, ttl);
legend(ax, 'Location', 'southwest', 'Interpreter', 'none');
end

function r = one_run_(d, o)
[~, folder] = fileparts(d);
fsec = dir(fullfile(d, 'midy_*.nc'));
fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(fsec) || isempty(fmeta)
    error('offshore_waves: %s needs midy_*.nc and sweep_metadata_*.nc', d);
end
fsec = fullfile(d, fsec(1).name);
fm = fullfile(d, fmeta(1).name);
r.label = regexprep(folder, '^sweep_\d+_', '');

x = double(rd_(fsec, {'x_caa', 'xC', 'xc'}));
z = double(rd_(fsec, {'z_aac', 'zC', 'zc'}));
t = double(ncread(fsec, 'time'));
r.dx = x(2) - x(1);
Lx = max(x) + r.dx / 2;
r.ysec = double(rd_(fsec, {'y_aca'}, NaN));
if isnan(r.ysec), r.ysec = gatt_(fm, 'shoal_y0', NaN); end

x_lo = gatt_(fm, 'jet_xs', 47e3) + 8e3;
if ~isempty(o.x_lo), x_lo = o.x_lo * 1e3; end
esw = gatt_(fm, 'east_sponge_width', 0);
if esw > 0, x_hi = Lx - esw - 2e3; else, x_hi = Lx - 15e3; end
if ~isempty(o.x_hi), x_hi = o.x_hi * 1e3; end
ix = find(x >= x_lo & x <= x_hi);
iz = find(z >= o.z_lo & z <= o.z_hi);
if numel(ix) < 16, error('offshore_waves: %s has only %d points in x = %g-%g km', r.label, numel(ix), x_lo / 1e3, x_hi / 1e3); end
if isempty(iz), error('offshore_waves: %s has no levels in z = %g to %g m', r.label, o.z_lo, o.z_hi); end
r.xw = [x(ix(1)) x(ix(end))];
r.xs = x(ix);
it = find(t >= t(end) - o.last * 86400);
r.nt = numel(it);

nx = numel(ix); nz = numel(iz);
rd3 = @(v, n) reshape(double(ncread(fsec, v, [ix(1) 1 iz(1) it(1)], [nx 1 nz n])), nx, nz, n);
Tf = rd3('T', numel(it));
Wf = rd3(pick_(fsec, {'w_c', 'w'}), numel(it));

% one-sided spectrum along x, Hann window, detrended; wavelengths 2 dx .. window
nk = floor(nx / 2);
k = (1:nk)' / (nx * r.dx);                 % cycles per m
r.lam = 1 ./ k;
hw = hann_(nx);
spec = @(s) spec_(s, hw, r.dx, nk);

S_eta = zeros(nk, 1); S_w = zeros(nk, 1); n_eta = 0; n_w = 0;
etas = []; ws = [];
zc = z(iz);
for n = 1:numel(it)
    Tm = mean(Tf(:, :, n), 1);             % window-mean profile
    dTdz = gradient(Tm, zc');
    for j = 1:nz
        wj = Wf(:, j, n);
        if all(isfinite(wj))
            S_w = S_w + spec(wj); n_w = n_w + 1;
            ws = [ws; detrend(wj)]; %#ok<AGROW>
        end
        if dTdz(j) < o.min_dTdz || any(~isfinite(Tf(:, j, n))), continue; end
        eta = -detrend(Tf(:, j, n)) / dTdz(j);
        S_eta = S_eta + spec(eta); n_eta = n_eta + 1;
        etas = [etas; eta]; %#ok<AGROW>
    end
end
if n_eta == 0, error('offshore_waves: %s has no level with dT/dz >= %g C/m', r.label, o.min_dTdz); end
r.S_eta = S_eta / n_eta; r.S_w = S_w / max(n_w, 1);
r.nlev = round(n_eta / numel(it));
r.eta_rms = sqrt(mean(etas .^ 2));
r.w_rms = sqrt(mean(ws .^ 2));
g = r.lam < 4 * r.dx;
r.grid = sum(r.S_eta(g)) / sum(r.S_eta);
r.grid_w = sum(r.S_w(g)) / sum(r.S_w);
band = ~g & r.lam <= r.lam(1) / 3;           % 4 dx .. a third of the window:
[~, p] = max(r.S_eta .* band); r.lam_pk = r.lam(p) / 1e3;   % the longest bins are the window-scale tilt
if r.grid > 0.95, r.lam_pk = NaN; end      % nothing resolved to peak

% grid-scale w through the whole column: rms profile and vertical coherence
zall = double(rd_(fsec, {'z_aac', 'zC', 'zc'}));
nza = numel(zall);
Wa = reshape(double(ncread(fsec, pick_(fsec, {'w_c', 'w'}), [ix(1) 1 1 it(1)], [nx 1 nza numel(it)])), nx, nza, []);
kk = (0:nx - 1)'; kk = min(kk, nx - kk) / (nx * r.dx);      % |wavenumber| of each FFT bin
hp = kk > 1 / (4 * r.dx);                                   % wavelengths below 4 dx
Wg = zeros(size(Wa));
for n = 1:size(Wa, 3)
    F = fft(detrend(Wa(:, :, n)));
    F(~hp, :) = 0;
    Wg(:, :, n) = real(ifft(F));
end
Wg(~isfinite(Wg)) = 0;
r.zall = zall(:);
r.wg = sqrt(squeeze(mean(mean(Wg .^ 2, 1), 3)))';
[~, jp] = max(r.wg);
r.wg_zpk = zall(jp);
r.wg_surf = r.wg(end) / r.wg(jp);
ref = Wg(:, jp, :);
num = squeeze(mean(mean(Wg .* ref, 1), 3))';
r.wg_corr = num ./ (r.wg * r.wg(jp));
H = -min(zall) + 0.5 * abs(zall(2) - zall(1));
lin = (zall(:) + H) / H;
c = corrcoef(r.wg, lin); r.wg_lin = c(1, 2);

% inertial or not: rotary spectrum in time of u + i v high-passed along x
U = rd3(pick_(fsec, {'u_c', 'u'}), numel(it)); V = rd3(pick_(fsec, {'v_c', 'v'}), numel(it));
Wc = U + 1i * V;                                           % nx, nz, nt
Wc(~isfinite(Wc)) = 0;
kx = (0:nx - 1)'; kx = min(kx, nx - kx) / (nx * r.dx);
keep = kx > 1 / (o.lam_hp * 1e3);
for n = 1:size(Wc, 3)                                      % high-pass along x
    F = fft(Wc(:, :, n)); F(~keep, :) = 0; Wc(:, :, n) = ifft(F);
end
nt = size(Wc, 3); dt = median(diff(t(it))) / 86400;        % days
r.f0 = 2 * 7.292115e-5 * sind(35.2480) * 86400 / (2 * pi); % cycles per day
X = reshape(permute(Wc, [3 1 2]), nt, []);                 % time x points
X = X - mean(X, 1);
ht = hann_(nt);
F = fft(X .* ht);
P = mean(abs(F) .^ 2, 2) * dt / sum(ht .^ 2);              % per cpd, two-sided
nh = floor(nt / 2);
r.fq = (1:nh)' / (nt * dt);                                % cpd
r.S_ccw = P(2:nh + 1);                                     % positive frequencies
r.S_cw = P(nt:-1:nt - nh + 1);                             % negative: clockwise
tot = sum(r.S_ccw) + sum(r.S_cw);
band = r.fq >= 0.8 * r.f0 & r.fq <= 1.25 * r.f0;
r.ni = sum(r.S_cw(band)) / tot;
r.cw = sum(r.S_cw) / tot;
[mc, ic] = max(r.S_cw); [mp, ipk] = max(r.S_ccw);
if mc >= mp, r.f_pk = -r.fq(ic) / r.f0; else, r.f_pk = r.fq(ipk) / r.f0; end

% the last snapshot at the level nearest mid-thermocline, for (c) and (d)
[~, jm] = min(abs(zc - (o.z_lo + o.z_hi) / 2));
Tm = mean(Tf(:, :, end), 1); dTdz = gradient(Tm, zc');
r.z_mid = zc(jm);
r.eta_last = -detrend(Tf(:, jm, end)) / max(dTdz(jm), o.min_dTdz);
end

function S = spec_(s, hw, dx, nk)
% one-sided power spectral density of a detrended, Hann-windowed series:
% sum(S) * dk equals the variance of the windowed series
s = detrend(s(:)) .* hw;
n = numel(s);
F = fft(s);
S = 2 * abs(F(2:nk + 1)) .^ 2 * dx / sum(hw .^ 2);   % per cycle/m, one-sided
if mod(n, 2) == 0, S(end) = S(end) / 2; end           % Nyquist is not doubled
S = S / 1e3;                                          % per cycle/km
end

function w = hann_(n)
w = 0.5 * (1 - cos(2 * pi * (0:n - 1)' / (n - 1)));
end

function d = find_run_(name, root)
% A full path, a path under root, or a label matched against run folders at
% any depth under root (sweep_NNN_<label>, or any folder name containing it).
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));
    c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]);
c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c)
    error('offshore_waves: no run folder matching "%s" under %s', name, root);
elseif numel(c) > 1
    fprintf('Several folders match "%s":\n', name);
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('offshore_waves: "%s" is ambiguous; pass cluster/run or a full path', name);
end
d = fullfile(c.folder, c.name);
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name);
    if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function n = pick_(f, names)
info = ncinfo(f);
have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('offshore_waves: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try
        d = ncread(f, names{k}); return;
    catch
    end
end
if nargin > 2, d = default; return; end
error('offshore_waves: none of {%s} in %s', strjoin(names, ', '), f);
end
