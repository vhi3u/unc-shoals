function T = lee_coherence(items, varargin)
% T = lee_coherence(items, ...)
%
% Coherent vortices or streaks in the shoal's lee? Under weak wind the wake's
% eddies stop being round vortices and turn streaky, while the lee's EKE
% stays high (local_sh.m). Hypothesis: the wind's current adds shear that
% strains the weak (Ro ~ 0.02-0.04) wake vortices into filaments; a vortex in
% strain survives only while its vorticity beats the strain by a margin
% (Moore & Saffman: strain / vorticity < ~0.15 for an elliptical vortex).
%
% Per run, from the surface slices (top_*.nc, 6-hourly u_c, v_c) over the
% last 'days', in the lee box (x in 'xbox' km, alongshore the 'lee_len' km
% past the shoal on the downstream side; the side follows the depth-mean
% current, as in local_sh.m). Primes are departures from the time mean over
% those days; "slow" is a 'lp_days' running mean of them, "fast" the rest
% (near-inertial: 2 pi / f = 20.7 h here).
%
%   EKE slow, fast   0.5 <u'^2 + v'^2> of each part, box and time mean
%   C                share of the eddy enstrophy zeta'^2 that sits in
%                    vortex cores, where rotation beats strain: Okubo-Weiss
%                    W' = s'^2 - zeta'^2 < -0.2 <zeta'^2> (s' the strain
%                    magnitude). Round vortices: most of it (~0.5+); streaks
%                    (parallel shear, zeta'^2 ~ s'^2): little. (The area mean
%                    of W' is no use: it integrates to a boundary term, ~0
%                    for any field that decays inside the box.)
%   cores            area share of those cores
%   elong            aspect ratio of the eddy vorticity's structures,
%                    sqrt(lambda1 / lambda2) of the tensor <grad zeta' grad zeta'>:
%                    1 round, >> 1 streaks
%   bearing          the structures' long axis, degrees clockwise from north
%                    (+ leaning offshore, east, going north)
%   zeta_e           rms eddy vorticity (in units of f)
%   (C, cores, elong, bearing, zeta_e: from each snapshot's eddy field, not
%   low-passed: a running mean smears eddies the current carries along it)
%   S_lee, S_in      mean-flow strain (time-mean surface field): rms over the
%                    lee box, and median |dv/dx| over the inflow box (the
%                    current's own cross-shelf shear) (units of f)
%   spin/strain      zeta_e / S_lee: below ~1 the eddies lose to the strain
%
% items: cluster names and/or 'cluster/label', as in local_sh.m. Default
%   {'cluster_weakwind250_120', 'cluster_res250_120/R250_Zs05'}
%
% Options:
%   'root'      sweep_output root (default: derecho scratch, or ../sweep_output)
%   'days'      last days of the surface slices used (30)
%   'lp_days'   running mean separating slow from fast (2)
%   'xbox'      lee box cross-shore extent, km ([2, shoal_length])
%   'lee_len'   lee box length, km (40)
%   'name'      figure name
% Prints a table, returns it, writes plots/lee_coherence_<name>.png (metrics)
% and plots/lee_coherence_maps_<name>.png (the last eddy vorticity field per
% run).

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'days', 30);
addParameter(ip, 'lp_days', 2);
addParameter(ip, 'xbox', []);
addParameter(ip, 'lee_len', 40);
addParameter(ip, 'name', '');
parse(ip, varargin{:});
o = ip.Results;
if nargin < 1 || isempty(items), items = {'cluster_weakwind250_120', 'cluster_res250_120/R250_Zs05'}; end
if ischar(items) || isstring(items), items = cellstr(items); end

runs = expand_(items, o.root);
R = cell(numel(runs), 1);
for k = 1:numel(runs)
    R{k} = one_(runs{k}, o);
end
R = R(~cellfun(@isempty, R));
if isempty(R), error('lee_coherence: no run had what it needs'); end
[~, ord] = sort(cellfun(@(r) r.tau, R));
R = R(ord);

% ── table ────────────────────────────────────────────────────────────────
col = @(f) cellfun(f, R);
T = table(col(@(r) r.tau), col(@(r) r.dir), col(@(r) r.eke_slow), col(@(r) r.eke_fast), col(@(r) r.C), ...
          col(@(r) r.cores), col(@(r) r.elong), col(@(r) r.bearing), col(@(r) r.zeta_e), col(@(r) r.S_lee), ...
          col(@(r) r.S_in), col(@(r) r.zeta_e / r.S_lee), ...
          'RowNames', matlab.lang.makeUniqueStrings(cellfun(@(r) r.label, R, 'UniformOutput', false)), ...
          'VariableNames', {'tau', 'dir', 'EKE_slow', 'EKE_fast', 'C', 'cores', 'elong', 'bearing', ...
                            'zeta_e', 'S_lee', 'S_in', 'spin_strain'});
fprintf(['\nLee coherence from the surface slices, last %g days; slow = %g-day running mean of the eddy field.\n' ...
         'C: share of eddy enstrophy in vortex cores (round vortices high, streaks low). elong: 1 round, >>1 streaks.\n' ...
         'zeta_e, S_lee, S_in in units of f.\n\n'], o.days, o.lp_days);
fprintf('%-14s %7s %4s | %9s %9s | %6s %6s %6s %8s | %7s %7s %7s %7s\n', 'run', 'tau', 'dir', 'EKE slow', ...
        'EKE fast', 'C', 'cores', 'elong', 'bearing', 'zeta_e', 'S_lee', 'S_in', 'spin/S');
fprintf('%s\n', repmat('-', 1, 118));
for k = 1:numel(R)
    r = R{k};
    fprintf('%-14s %7.3f %4s | %9.2e %9.2e | %6.2f %6.2f %6.2f %8.0f | %7.3f %7.3f %7.3f %7.2f\n', ...
            r.label, r.tau, ternary_(r.dir > 0, '+', '-'), r.eke_slow, r.eke_fast, r.C, r.cores, r.elong, ...
            r.bearing, r.zeta_e, r.S_lee, r.S_in, r.zeta_e / r.S_lee);
end
fprintf(['\nIf the wind''s shear strains the vortices into streaks: C falls, elong rises and\n' ...
         'spin/S falls as |tau| grows, for both signs of tau, while EKE slow need not fall.\n\n']);

% ── figure 1: metrics ────────────────────────────────────────────────────
if isempty(o.name), o.name = strjoin(unique(cellfun(@(r) r.cluster, R, 'UniformOutput', false))', '__'); end
outdir = fullfile(here, '..', 'plots');
if ~isfolder(outdir), mkdir(outdir); end
pal = double([0x25 0x7d 0xe0; 0xf4 0x72 0x30; 0x00 0xb8 0x94]) / 255;
ink2 = [0.4 0.4 0.4];
tau = col(@(r) r.tau);
f = figure('Color', 'w', 'Position', [50 50 1800 950], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); prep_(ax);
plot(ax, tau, col(@(r) r.C), 'o-', 'Color', pal(1, :), 'LineWidth', 2, 'MarkerFaceColor', pal(1, :), ...
     'DisplayName', 'enstrophy share in cores');
plot(ax, tau, col(@(r) r.cores), 's-', 'Color', pal(2, :), 'LineWidth', 2, 'MarkerFaceColor', pal(2, :), ...
     'DisplayName', 'vortex-core area share');
yline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off'); xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
ylim(ax, [0 1]);
xlabel(ax, '\tau (N m^{-2}); < 0 downwelling, > 0 upwelling'); ylabel(ax, 'share');
title(ax, '(a) vortex cores (high: round vortices, low: streaks)');
legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
plot(ax, tau, col(@(r) r.elong), 'o-', 'Color', 'k', 'LineWidth', 2, 'MarkerFaceColor', 'k');
for k = 1:numel(R)
    text(ax, tau(k), R{k}.elong, sprintf('  %.0f°', R{k}.bearing), 'FontSize', 8, 'Color', ink2);
end
yline(ax, 1, ':', 'Color', ink2); xline(ax, 0, ':', 'Color', ink2);
xlabel(ax, '\tau (N m^{-2})'); ylabel(ax, 'aspect ratio of eddy vorticity structures');
title(ax, '(b) elongation (labels: long-axis bearing from north)');

ax = nexttile(tl); prep_(ax);
plot(ax, tau, col(@(r) r.eke_slow), 'o-', 'Color', pal(3, :), 'LineWidth', 2, 'MarkerFaceColor', pal(3, :), ...
     'DisplayName', sprintf('slow (> %g d)', o.lp_days));
plot(ax, tau, col(@(r) r.eke_fast), 's-', 'Color', pal(2, :), 'LineWidth', 2, 'MarkerFaceColor', pal(2, :), ...
     'DisplayName', 'fast (near-inertial and up)');
set(ax, 'YScale', 'log'); xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
xlabel(ax, '\tau (N m^{-2})'); ylabel(ax, 'surface EKE in the lee (m^2 s^{-2})');
title(ax, '(c) slow eddies vs fast motion');
legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
plot(ax, tau, col(@(r) r.zeta_e), 'o-', 'Color', pal(1, :), 'LineWidth', 2, 'MarkerFaceColor', pal(1, :), ...
     'DisplayName', '\zeta_e eddy vorticity, rms');
plot(ax, tau, col(@(r) r.S_lee), 's-', 'Color', pal(2, :), 'LineWidth', 2, 'MarkerFaceColor', pal(2, :), ...
     'DisplayName', 'S_{lee} mean strain in the lee');
plot(ax, tau, col(@(r) r.S_in), '^--', 'Color', ink2, 'LineWidth', 1.5, 'DisplayName', 'S_{in} |dv/dx| of the inflow');
xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
xlabel(ax, '\tau (N m^{-2})'); ylabel(ax, 'units of f');
title(ax, '(d) eddy spin and the mean flow''s strain');
legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
x = col(@(r) r.zeta_e / r.S_lee); yv = col(@(r) r.C);
cl = max(abs(tau)); if cl == 0, cl = 1; end
scatter(ax, x, yv, 70, tau, 'filled', 'MarkerEdgeColor', 'k');
for k = 1:numel(R)
    text(ax, x(k), yv(k), ['  ' R{k}.label], 'FontSize', 8, 'Color', ink2, 'Interpreter', 'none');
end
colormap(ax, diverging_()); clim(ax, [-1 1] * cl);
cb = colorbar(ax); cb.Label.String = '\tau (N m^{-2})';
xline(ax, 1, ':', 'Color', ink2);
xlabel(ax, '\zeta_e / S_{lee}'); ylabel(ax, 'enstrophy share in cores');
title(ax, '(e) do vortices need to out-spin the strain?');

ax = nexttile(tl); prep_(ax);
plot(ax, tau, x, 'o-', 'Color', 'k', 'LineWidth', 2, 'MarkerFaceColor', 'k');
yline(ax, 1, ':', 'Color', ink2); xline(ax, 0, ':', 'Color', ink2);
xlabel(ax, '\tau (N m^{-2})'); ylabel(ax, '\zeta_e / S_{lee}');
title(ax, '(f) spin over strain');
title(tl, sprintf('Coherent vortices or streaks in the lee? (surface, last %g days)', o.days), 'FontWeight', 'bold');
png = fullfile(outdir, ['lee_coherence_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);

% ── figure 2: the last slow vorticity field per run ──────────────────────
n = numel(R);
f = figure('Color', 'w', 'Position', [50 50 320 * n + 140 640], 'Visible', 'off');
tl = tiledlayout(f, 1, n, 'TileSpacing', 'compact', 'Padding', 'compact');
zl = max(cellfun(@(r) prctile(abs(r.map(:)), 99), R)); if ~isfinite(zl) || zl == 0, zl = 0.05; end
for k = 1:n
    r = R{k};
    ax = nexttile(tl);
    pcolor(ax, r.mx, r.my, r.map'); shading(ax, 'flat');
    colormap(ax, diverging_()); clim(ax, [-1 1] * zl);
    axis(ax, 'equal', 'tight'); set(ax, 'TickDir', 'out', 'Color', [0.75 0.75 0.75]);
    xlabel(ax, 'x (km)'); if k == 1, ylabel(ax, 'y (km)'); end
    title(ax, {r.label, sprintf('tau %.3f, C %.2f, elong %.1f', r.tau, r.C, r.elong)}, 'Interpreter', 'none', ...
          'FontWeight', 'normal');
end
cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = '\zeta''/f, last snapshot';
tl.OuterPosition = [0 0 1 0.9];                              % room for the title: tiles of fixed aspect
annotation(f, 'textbox', [0 0.92 1 0.07], 'String', {'Eddy vorticity in the lee, last snapshot', ...
           '(the side downstream of the shoal; C: enstrophy share in vortex cores)'}, ...
           'HorizontalAlignment', 'center', 'EdgeColor', 'none', 'FontWeight', 'bold', 'FontSize', 12);
png = fullfile(outdir, ['lee_coherence_maps_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_(d, o)
r = [];
ft = dir(fullfile(d, 'top_*.nc')); fa = dir(fullfile(d, 'time_avg_3d_*.nc')); fm = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(ft), warning('lee_coherence: no top_*.nc in %s', d); return; end
ft = fullfile(d, ft(1).name);
if isempty(fm), fm = ''; else, fm = fullfile(d, fm(1).name); end
[cl, folder] = fileparts(d); [~, r.cluster] = fileparts(cl);
r.label = regexprep(folder, '^sweep_(\d+_)?', '');
Ly = att_(fm, 'Ly', 200e3);
y0 = att_(fm, 'shoal_y0', Ly / 2); sig = att_(fm, 'sigma', 8e3);
Ls = att_(fm, 'shoal_length', 40e3);
r.tau = att_(fm, 'wind_stress_mean', att_(fm, 'wind_stress', 0));
f0 = 2 * 7.292115e-5 * sind(35.2480);
xb = o.xbox; if isempty(xb), xb = [2, Ls / 1e3]; end

x = double(rd_(ft, {'x_caa', 'xC', 'xc'})); y = double(rd_(ft, {'y_aca', 'yC', 'yc'}));
xk = x / 1e3; yk = y / 1e3;
south = [25, (y0 - 3 * sig) / 1e3 - 5];
north = [(y0 + 3 * sig) / 1e3 + 5, min((y0 + 3 * sig) / 1e3 + 5 + o.lee_len, Ly / 1e3 - 25)];
south(1) = max(south(1), south(2) - o.lee_len);

% which way the current goes: the depth-mean v in both outer boxes
% (time_avg_3d, last record), else the surface slice's
r.dir = 1;
vs = [NaN NaN]; bxs = {south, north};
for b = 1:2
    vs(b) = mean_v_(fa, d, ft, xk, yk, xb, bxs{b});
end
if mean(vs, 'omitnan') < 0, r.dir = -1; end
if r.dir > 0, lee = north; inb = south; else, lee = south; inb = north; end

t = double(ncread(ft, 'time'));
kt = find(t >= t(end) - o.days * 86400);
dt = median(diff(t));
w = max(1, round(o.lp_days * 86400 / dt));
un = pick_(ft, {'u_c', 'u'}); vn = pick_(ft, {'v_c', 'v'});

% lee box
ii = find(xk >= xb(1) & xk <= xb(2)); jj = find(yk >= lee(1) & yk <= lee(2));
U = rd3_(ft, un, ii, jj, kt); V = rd3_(ft, vn, ii, jj, kt);
land = all(U == 0, 3) & all(V == 0, 3);
U(repmat(land, 1, 1, numel(kt))) = NaN; V(repmat(land, 1, 1, numel(kt))) = NaN;
dx = x(2) - x(1); dy = y(2) - y(1);
Ub = mean(U, 3); Vb = mean(V, 3);
up = U - Ub; vp = V - Vb;
us = movmean(up, w, 3, 'Endpoints', 'shrink'); vsl = movmean(vp, w, 3, 'Endpoints', 'shrink');
uf = up - us; vf = vp - vsl;
r.eke_slow = mean(0.5 * (us.^2 + vsl.^2), 'all', 'omitnan');
r.eke_fast = mean(0.5 * (uf.^2 + vf.^2), 'all', 'omitnan');

% eddy vorticity, strain, Okubo-Weiss, per snapshot (unfiltered: the low-pass
% would smear eddies advected by the current along it; near-inertial motion is
% near uniform and carries little vorticity)
num = 0; den = 0; core = []; zz = []; a = 0; bb = 0; c = 0;
for q = 1:numel(kt)
    [z, s2, zx, zy] = kin_(up(:, :, q), vp(:, :, q), dx, dy);
    m = isfinite(z) & isfinite(s2);
    if ~any(m(:)), continue; end
    zm = z(m); W = s2(m) - zm.^2;
    in = W < -0.2 * mean(zm.^2);
    num = num + sum(zm(in).^2); den = den + sum(zm.^2);
    core(end + 1) = mean(in);                                   %#ok<AGROW>
    zz(end + 1) = mean(z(m).^2);                                %#ok<AGROW>
    g = isfinite(zx) & isfinite(zy);
    a = a + sum(zx(g).^2); bb = bb + sum(zy(g).^2); c = c + sum(zx(g) .* zy(g));
end
r.C = num / den;
r.cores = mean(core);
r.zeta_e = sqrt(mean(zz)) / f0;
l1 = (a + bb) / 2 + sqrt(((a - bb) / 2)^2 + c^2); l2 = (a + bb) / 2 - sqrt(((a - bb) / 2)^2 + c^2);
r.elong = sqrt(l1 / max(l2, eps * l1));
th = 0.5 * atan2(2 * c, a - bb);                                % strongest gradient, from x
r.bearing = mod(-th * 180 / pi + 90, 180) - 90;                 % long axis, clockwise from north
[~, s2b] = kin_(Ub, Vb, dx, dy);
r.S_lee = sqrt(mean(s2b(:), 'omitnan')) / f0;
[z_last] = kin_(up(:, :, end), vp(:, :, end), dx, dy);
r.map = z_last / f0; r.mx = xk(ii); r.my = yk(jj);

% the inflow's own cross-shelf shear, time-mean surface field
ii2 = find(xk >= xb(1) & xk <= xb(2)); jj2 = find(yk >= inb(1) & yk <= inb(2));
kk = kt(1:max(1, round(numel(kt) / 30)):end);                  % ~30 snapshots are plenty for a mean
Vi = mean(rd3_(ft, vn, ii2, jj2, kk), 3);
Vi(Vi == 0) = NaN;
[~, dvdx] = gradient(Vi, dy, dx);
r.S_in = median(abs(dvdx(:)), 'omitnan') / f0;
fprintf('%-14s %d snapshots, slow = %d-record running mean, lee y %.0f-%.0f km\n', r.label, numel(kt), w, lee);
end

function [z, s2, zx, zy] = kin_(u, v, dx, dy)
% u, v (x, y): vorticity, squared strain, and the vorticity's gradient
[uy, ux] = gradient(u, dy, dx); [vy, vx] = gradient(v, dy, dx);
z = vx - uy;
s2 = (ux - vy).^2 + (vx + uy).^2;
[zy, zx] = gradient(z, dy, dx);
end

function v = mean_v_(fa, d, ft, xk, yk, xb, box)
v = NaN;
ii = find(xk >= xb(1) & xk <= xb(2)); jj = find(yk >= box(1) & yk <= box(2));
if isempty(ii) || isempty(jj), return; end
if ~isempty(fa)
    fa = fullfile(d, fa(1).name);
    nt = numel(ncread(fa, 'time')); nz = numel(rd_(fa, {'z_aac', 'zC', 'zc'}));
    V = double(ncread(fa, pick_(fa, {'v_c', 'v'}), [ii(1) jj(1) 1 nt], [numel(ii) numel(jj) nz 1]));
    Tt = double(ncread(fa, 'T', [ii(1) jj(1) 1 nt], [numel(ii) numel(jj) nz 1]));
    V(Tt == 0 | ~isfinite(Tt)) = NaN;
    v = median(mean(V, 3, 'omitnan'), 'all', 'omitnan');
else
    t = ncread(ft, 'time');
    V = rd3_(ft, pick_(ft, {'v_c', 'v'}), ii, jj, numel(t));
    V(V == 0) = NaN;
    v = median(V, 'all', 'omitnan');
end
end

function A = rd3_(f, name, ii, jj, kt)
% (x, y, time) of a surface slice; kt need not be contiguous
k0 = kt(1); nk = kt(end) - kt(1) + 1;
info = ncinfo(f, name); nd = numel(info.Size);
if nd == 4
    A = double(ncread(f, name, [ii(1) jj(1) 1 k0], [numel(ii) numel(jj) 1 nk]));
    A = reshape(A, numel(ii), numel(jj), nk);
else
    A = double(ncread(f, name, [ii(1) jj(1) k0], [numel(ii) numel(jj) nk]));
end
A = A(:, :, kt - k0 + 1);
end

function runs = expand_(items, root)
runs = {};
for k = 1:numel(items)
    it = items{k};
    p = fullfile(root, it);
    if isfolder(p) && ~isempty(dir(fullfile(p, 'top_*.nc')))
        runs{end + 1} = p;                                   %#ok<AGROW>
    elseif isfolder(p)
        d = dir(fullfile(p, 'sweep_*')); d = d([d.isdir]);
        for j = 1:numel(d)
            if ~isempty(dir(fullfile(p, d(j).name, 'top_*.nc')))
                runs{end + 1} = fullfile(p, d(j).name);     %#ok<AGROW>
            end
        end
    else
        [cl, lab] = fileparts(it);
        d = dir(fullfile(root, cl, ['*' lab])); d = d([d.isdir]);
        d = d(~cellfun(@isempty, regexp({d.name}, ['(^|_)' regexptranslate('escape', lab) '$'], 'once')));
        if isempty(d), warning('lee_coherence: no run %s under %s', it, root); continue; end
        runs{end + 1} = fullfile(d(1).folder, d(1).name);   %#ok<AGROW>
    end
end
if isempty(runs), error('lee_coherence: no runs found for {%s} under %s', strjoin(items, ', '), root); end
end

function prep_(ax)
hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', [0.4 0.4 0.4], 'YColor', [0.4 0.4 0.4]);
end

function cm = diverging_()
blue = double([0x17 0x57 0xac]) / 255; mid = double([0xef 0xef 0xef]) / 255; red = double([0xb5 0x2a 0x2b]) / 255;
n = 128; s = linspace(0, 1, n)';
cm = [blue + (mid - blue) .* s; mid + (red - mid) .* s(2:end)];
end

function s = ternary_(c, a, b)
if c, s = a; else, s = b; end
end

function v = att_(f, name, default)
v = default;
if isempty(f), return; end
try
    a = ncreadatt(f, '/', name);
    if isnumeric(a), v = double(a); end
catch
end
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('lee_coherence: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
error('lee_coherence: none of {%s} in %s', strjoin(names, ', '), f);
end
