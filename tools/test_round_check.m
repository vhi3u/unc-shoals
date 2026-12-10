function S = test_round_check(runs, varargin)
% S = test_round_check(runs, ...)
%
% Quick health check of finished runs, written for the paper sweep's test round
% (PS_R and PS_Wp02, src/sweep/submit_paper_sweep_test.sh). For each run it
% prints PASS / WARN / FAIL lines and a short table, then draws one figure.
%
%   1. COMPLETE   time_avg_3d reaches sim_days (default 50) and top_* has a
%                 snapshot at that day.
%   2. FINITE     no NaN/Inf in the daily surface u, v, T (top_*) or in the
%                 last 3-D window (u_c, v_c, T).
%   3. SPEEDS     surface max |u_h| per day stays under 'umax' (default 0.5 m/s;
%                 the inflow is 0.075). FAIL above 1 m/s.
%   4. SETTLED    the domain-mean surface KE over days 20-50 (the analysed span):
%                 its change from the first to the last 5 days of the span,
%                 relative to its mean. WARN above 'drift' (default 0.25).
%   5. BUDGET     per 5-day window, the volume budget of the box between the
%                 inflow row (y = strip + 1 km), the outflow row (Ly - strip -
%                 1 km) and the east boundary (last cell, x ~ Lx):
%                     Q_in - Q_out - Q_east = residual
%                 should be small against Q_in once spun up (steady, rigid
%                 coast, no flow through the bottom). WARN above 'resid'
%                 (default 0.10) in any analysed window.
%   6. EAST EDGE  pile-up against the radiative east boundary: the depth-mean v
%                 within 2 km of x = Lx against the same at x = 80-90 km
%                 (y-averaged over the box, last window). WARN if more than 3x.
%                 And the surface-layer u (above the profile's first sign
%                 change, y-averaged) at x = 80 km and at the edge, against
%                 the Ekman transport tau / (rho0 f): with wind both should be
%                 close to it and to each other (no blocking at the boundary).
%   7. SOUTH      the inflow at the inflow row (x < 90 km, last window) against
%                 the first run's (the reference): the wind's Ekman flow must
%                 not choke or reverse the inflow strip. WARN if off by more
%                 than 25%.
%
% x > 90 km is normally left out of the analysis; here it is kept on purpose,
% since the east boundary is what is being checked.
%
% runs: cell of run names (cluster/label, label, or folder), as steering_test.
%   test_round_check('paper_sweep')    paper_sweep/PS_R and paper_sweep/PS_Wp02
% Options:
%   'root'   sweep_output root (default: derecho scratch, or ../sweep_output)
%   'days'   expected run length, days (default 50)
%   'span'   analysed span, days (default [20 50])
%   'strip'  relaxation strip width, km (default 20)
%   'umax'   WARN above this surface speed, m/s (default 0.5)
%   'drift'  WARN above this relative KE drift over the span (default 0.25)
%   'resid'  WARN above this relative budget residual (default 0.10)
%   'name'   figure name (default 'paper_sweep_test')
%   'outdir' default ../plots
% Writes <outdir>/test_round_check_<name>.png. S holds the numbers; S.ok is
% false if any check FAILed or WARNed.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'days', 50);
addParameter(ip, 'span', [20 50]);
addParameter(ip, 'strip', 20);
addParameter(ip, 'umax', 0.5);
addParameter(ip, 'drift', 0.25);
addParameter(ip, 'resid', 0.10);
addParameter(ip, 'name', 'paper_sweep_test');
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
parse(ip, varargin{:});
o = ip.Results;
if (ischar(runs) || isstring(runs)) && strcmp(runs, 'paper_sweep')
    runs = {'paper_sweep/PS_R', 'paper_sweep/PS_Wp02'};
end
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if ~isfolder(o.outdir), mkdir(o.outdir); end

S = struct('ok', true, 'runs', {{}});
for k = 1:numel(runs)
    fprintf('\n=== %s ===\n', runs{k});
    try
        r = one_run_(find_run_(runs{k}, o.root), o);
    catch err
        fprintf('FAIL  could not read the run: %s\n', err.message);
        S.ok = false; continue;
    end
    if ~isempty(S.runs) && isfield(S.runs{1}, 'Qin_shelf')
        q = r.Qin_shelf / S.runs{1}.Qin_shelf;
        r.ok = report_(r.ok, abs(q - 1) <= 0.25, 'WARN', ...
            sprintf('south: inflow %.2fx that of %s (WARN outside 0.75-1.25)', q, S.runs{1}.label));
    end
    S.ok = S.ok && r.ok;
    S.runs{end + 1} = r;
end
if isempty(S.runs), fprintf('\ntest_round_check: no run could be read.\n'); return; end
draw_(S.runs, o);
fprintf('\n=== test_round_check: %s ===\n', ...
        ternary_(S.ok, 'ALL PASS', 'SOMETHING TO LOOK AT (WARN/FAIL above)'));
end

% ═════════════════════════════════════════════════════════════════════════
function r = one_run_(d, o)
f0 = 8.4168e-5; rho0 = 1024;                         % FPlane(35.248), sweep rho0
[~, folder] = fileparts(d);
r.label = regexprep(folder, '^sweep_\d+_', '');
r.ok = true;
fa = dir(fullfile(d, 'time_avg_3d_*.nc')); ft = dir(fullfile(d, 'top_*.nc'));
fm = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(fa) || isempty(ft), error('needs time_avg_3d_*.nc and top_*.nc in %s', d); end
fa = fullfile(d, fa(1).name); ft = fullfile(d, ft(1).name);
tau = NaN; v0 = 0.075;
if ~isempty(fm)
    fm = fullfile(d, fm(1).name);
    tau = gatt_(fm, 'wind_stress', NaN); v0 = gatt_(fm, 'v0', 0.075);
end
if isnan(tau), tau = tau_from_toml_(r.label); end
r.tau = tau;

% ── 1. complete ─────────────────────────────────────────────────────────
ta = double(ncread(fa, 'time')) / 86400; tt = double(ncread(ft, 'time')) / 86400;
r.t_end = min(ta(end), tt(end));
r.ok = report_(r.ok, ta(end) >= o.days - 0.01 && tt(end) >= o.days - 0.01, 'FAIL', ...
    sprintf('complete: time_avg_3d to day %.2f (%d windows), top_* to day %.2f; expected %g', ...
            ta(end), numel(ta) - (ta(1) == 0), tt(end), o.days));

% ── 2-4. surface fields, every day ──────────────────────────────────────
x = double(rd_(fa, {'x_caa', 'xC', 'xc'})); y = double(rd_(fa, {'y_aca', 'yC', 'yc'}));
z = double(rd_(fa, {'z_aac', 'zC', 'zc'})); z = z(:);
dz = double(rd_(fa, {'Δz_aac'}, [])); if isempty(dz), dz = gradient(z); end; dz = dz(:);
dx = x(2) - x(1); dy = y(2) - y(1); Lx = x(end) + dx / 2; Ly = y(end) + dy / 2;
us = sq_(ncread(ft, pick_(ft, {'u_c', 'u'}))); vs = sq_(ncread(ft, pick_(ft, {'v_c', 'v'})));
Ts = sq_(ncread(ft, 'T'));
bad = nnz(~isfinite(us)) + nnz(~isfinite(vs)) + nnz(~isfinite(Ts));
wet = Ts ~= 0 & isfinite(Ts);
sp = sqrt(us .^ 2 + vs .^ 2); sp(~wet) = NaN;
r.t_top = tt; r.smax = squeeze(max(sp, [], [1 2], 'omitnan'));
ke = 0.5 * sp .^ 2; r.ke = squeeze(mean(ke, [1 2], 'omitnan')) * 1e4;   % cm^2/s^2

nt = numel(ta);
nu = pick_(fa, {'u_c', 'u'}); nv = pick_(fa, {'v_c', 'v'});
u3 = double(ncread(fa, nu, [1 1 1 nt], [Inf Inf Inf 1]));
v3 = double(ncread(fa, nv, [1 1 1 nt], [Inf Inf Inf 1]));
T3 = double(ncread(fa, 'T', [1 1 1 nt], [Inf Inf Inf 1]));
bad3 = nnz(~isfinite(u3)) + nnz(~isfinite(v3)) + nnz(~isfinite(T3));
r.ok = report_(r.ok, bad == 0 && bad3 == 0, 'FAIL', ...
    sprintf('finite: %d non-finite values in the daily surface fields, %d in the last 3-D window', bad, bad3));

ispan = tt >= o.span(1) & tt <= o.span(2);
smax = max(r.smax(ispan));
lvl = 'WARN'; if smax > 1, lvl = 'FAIL'; end
r.ok = report_(r.ok, smax <= o.umax, lvl, ...
    sprintf('speeds: surface max |u_h| over days %g-%g is %.3f m/s (WARN above %.2f)', o.span, smax, o.umax));

e0 = mean(r.ke(tt >= o.span(1) & tt < o.span(1) + 5)); e1 = mean(r.ke(tt > o.span(2) - 5 & tt <= o.span(2)));
r.drift = (e1 - e0) / mean(r.ke(ispan));
r.ok = report_(r.ok, abs(r.drift) <= o.drift, 'WARN', ...
    sprintf('settled: mean surface KE %.2f -> %.2f cm^2/s^2 (days %g-%g to %g-%g), change %+.0f%% of its mean (WARN above %.0f%%)', ...
            e0, e1, o.span(1), o.span(1) + 5, o.span(2) - 5, o.span(2), 100 * r.drift, 100 * o.drift));

% ── 5. volume budget per window ─────────────────────────────────────────
s = o.strip * 1e3;
[~, jin] = min(abs(y - (s + 1e3))); [~, jout] = min(abs(y - (Ly - s - 1e3)));
jbox = jin:jout; ie = numel(x);
r.t_win = ta(ta > 0); r.Qin = nan(size(r.t_win)); r.Qout = r.Qin; r.Qeast = r.Qin;
iw = find(ta > 0);
for n = 1:numel(iw)
    m = iw(n);
    vi = squeeze(double(ncread(fa, nv, [1 jin 1 m], [Inf 1 Inf 1])));
    ti = squeeze(double(ncread(fa, 'T', [1 jin 1 m], [Inf 1 Inf 1])));
    vo = squeeze(double(ncread(fa, nv, [1 jout 1 m], [Inf 1 Inf 1])));
    to = squeeze(double(ncread(fa, 'T', [1 jout 1 m], [Inf 1 Inf 1])));
    ue = squeeze(double(ncread(fa, nu, [ie jbox(1) 1 m], [1 numel(jbox) Inf 1])));
    te = squeeze(double(ncread(fa, 'T', [ie jbox(1) 1 m], [1 numel(jbox) Inf 1])));
    vi(ti == 0) = 0; vo(to == 0) = 0; ue(te == 0) = 0;
    r.Qin(n) = sum(vi * dz) * dx / 1e6;            % Sv
    r.Qout(n) = sum(vo * dz) * dx / 1e6;
    r.Qeast(n) = sum(ue * dz) * dy / 1e6;
end
r.resid = (r.Qin - r.Qout - r.Qeast) ./ abs(r.Qin);
an = r.t_win > o.span(1) + 1e-6 & r.t_win <= o.span(2) + 1e-6;
fprintf('      window (day)  Q_in (mSv)  Q_out (mSv)  Q_east (mSv)  residual/Q_in\n');
for n = 1:numel(r.t_win)
    fprintf('      %6.1f       %8.1f    %8.1f     %8.1f       %+6.1f%%%s\n', r.t_win(n), 1e3 * r.Qin(n), ...
            1e3 * r.Qout(n), 1e3 * r.Qeast(n), 100 * r.resid(n), ternary_(an(n), '', '   (spin-up)'));
end
rmax = max(abs(r.resid(an)));
r.ok = report_(r.ok, ~isempty(rmax) && rmax <= o.resid, 'WARN', ...
    sprintf('budget: largest |Q_in - Q_out - Q_east| / Q_in in days %g-%g is %.1f%% (WARN above %.0f%%)', ...
            o.span, 100 * rmax, 100 * o.resid));

% ── 6. east edge, last window ───────────────────────────────────────────
wet3 = T3 ~= 0;
u3(~wet3) = 0; v3(~wet3) = 0;
dz3 = reshape(dz, 1, 1, []);
h = sum(wet3 .* dz3, 3);
vbar = sum(v3 .* dz3, 3) ./ max(h, 1);              % depth-mean v
vbar = mean(vbar(:, jbox), 2);
ib = x >= Lx - 2e3; ii = x >= 80e3 & x <= 90e3;
r.edge_ratio = mean(abs(vbar(ib))) / max(mean(abs(vbar(ii))), 1e-6);
r.ok = report_(r.ok, r.edge_ratio <= 3, 'WARN', ...
    sprintf('east edge: depth-mean |v| within 2 km of x = Lx is %.1fx that at x = 80-90 km (WARN above 3x): %.3f against %.3f m/s', ...
            r.edge_ratio, mean(abs(vbar(ib))), mean(abs(vbar(ii)))));
% u profiles (y-averaged over the box) at x = 80 km and at the edge
[~, i80] = min(abs(x - 80e3));
r.z = z;
r.u80 = squeeze(mean(u3(i80, jbox, :), 2)); r.ue = squeeze(mean(u3(ie, jbox, :), 2));
w80 = squeeze(any(wet3(i80, jbox, :), 2)); we = squeeze(any(wet3(ie, jbox, :), 2));
r.u80(~w80) = NaN; r.ue(~we) = NaN;
r.UE = tau / (rho0 * f0);                           % Ekman transport, m^2/s
r.Us80 = surface_layer_(r.u80, dz); r.Use = surface_layer_(r.ue, dz);
if tau ~= 0
    ok = r.Us80 > 0.5 * r.UE && r.Use > 0.5 * r.UE && r.Use < 2 * r.UE;
    r.ok = report_(r.ok, ok, 'WARN', ...
        sprintf('ekman: surface-layer u transport %.3f m^2/s at x = 80 km, %.3f at the edge; tau/(rho0 f) = %.3f (WARN outside 0.5-2x)', ...
                r.Us80, r.Use, r.UE));
else
    fprintf('INFO  ekman: no wind; surface-layer u transport %.3f m^2/s at x = 80 km, %.3f at the edge\n', r.Us80, r.Use);
end

% ── 7. south: the inflow against v0 ─────────────────────────────────────
vi = squeeze(double(ncread(fa, nv, [1 jin 1 nt], [Inf 1 Inf 1])));
ti = squeeze(double(ncread(fa, 'T', [1 jin 1 nt], [Inf 1 Inf 1])));
xs = x <= 90e3;                                     % the shelf and slope, where v0 is set
area = sum((ti(xs, :) ~= 0) * dz) * dx;
Qin_shelf = sum((vi(xs, :) .* (ti(xs, :) ~= 0)) * dz) * dx;
r.Qin_shelf = Qin_shelf;
fprintf('INFO  south: inflow row (x < 90 km, last window) carries %.0f mSv (v0 * wet area would be %.0f mSv)\n', ...
        1e3 * Qin_shelf / 1e6, 1e3 * v0 * area / 1e6);
end

% ═════════════════════════════════════════════════════════════════════════
function draw_(R, o)
n = numel(R);
f = figure('Color', 'w', 'Position', [40 40 1500, 820], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
c = lines(n);

ax = nexttile(tl); hold(ax, 'on'); box(ax, 'on');
for k = 1:n, plot(ax, R{k}.t_top, R{k}.ke, 'Color', c(k, :), 'LineWidth', 1.3, 'DisplayName', R{k}.label); end
xline(ax, o.span, ':k', 'HandleVisibility', 'off');
xlabel(ax, 'day'); ylabel(ax, 'cm^2 s^{-2}'); title(ax, 'mean surface KE'); legend(ax, 'Location', 'best');

ax = nexttile(tl); hold(ax, 'on'); box(ax, 'on');
for k = 1:n, plot(ax, R{k}.t_top, R{k}.smax, 'Color', c(k, :), 'LineWidth', 1.3, 'DisplayName', R{k}.label); end
yline(ax, o.umax, '--r', 'HandleVisibility', 'off'); xline(ax, o.span, ':k', 'HandleVisibility', 'off');
xlabel(ax, 'day'); ylabel(ax, 'm s^{-1}'); title(ax, 'surface max |u_h|');

ax = nexttile(tl); hold(ax, 'on'); box(ax, 'on');
for k = 1:n
    plot(ax, R{k}.t_win, 100 * R{k}.resid, 'o-', 'Color', c(k, :), 'LineWidth', 1.3, 'DisplayName', R{k}.label);
end
yline(ax, 100 * [-o.resid o.resid], '--r', 'HandleVisibility', 'off'); yline(ax, 0, '-k', 'HandleVisibility', 'off');
xlabel(ax, 'window end (day)'); ylabel(ax, '% of Q_{in}'); title(ax, 'volume budget residual (Q_{in} - Q_{out} - Q_{east})');

ax = nexttile(tl); hold(ax, 'on'); box(ax, 'on');
for k = 1:n
    plot(ax, 1e3 * R{k}.Qin, R{k}.t_win, '-', 'Color', c(k, :), 'LineWidth', 1.3, 'DisplayName', [R{k}.label ' in']);
    plot(ax, 1e3 * R{k}.Qout, R{k}.t_win, '--', 'Color', c(k, :), 'LineWidth', 1.3, 'DisplayName', [R{k}.label ' out']);
    plot(ax, 1e3 * R{k}.Qeast, R{k}.t_win, ':', 'Color', c(k, :), 'LineWidth', 1.6, 'DisplayName', [R{k}.label ' east']);
end
set(ax, 'YDir', 'reverse'); xlabel(ax, 'mSv'); ylabel(ax, 'window end (day)');
title(ax, 'box transports'); legend(ax, 'Location', 'best', 'FontSize', 7);

ax = nexttile(tl, [1 2]); hold(ax, 'on'); box(ax, 'on');
for k = 1:n
    plot(ax, 100 * R{k}.u80, R{k}.z, '-', 'Color', c(k, :), 'LineWidth', 1.3, 'DisplayName', [R{k}.label ', x = 80 km']);
    plot(ax, 100 * R{k}.ue, R{k}.z, '--', 'Color', c(k, :), 'LineWidth', 1.3, 'DisplayName', [R{k}.label ', east edge']);
end
xline(ax, 0, '-k', 'HandleVisibility', 'off');
xlabel(ax, 'u (cm s^{-1}), y-mean over the box, last window'); ylabel(ax, 'z (m)');
title(ax, 'cross-shore velocity: a wind run should show the same surface Ekman layer at 80 km and at the edge');
legend(ax, 'Location', 'southeast');

png = fullfile(char(java.io.File(o.outdir).getCanonicalPath()), ['test_round_check_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130); close(f);
fprintf('\nWrote %s\n', png);
end

% ═════════════════════════════════════════════════════════════════════════
function ok = report_(ok, pass, lvl, msg)
if pass, fprintf('PASS  %s\n', msg); else, fprintf('%s  %s\n', lvl, msg); ok = false; end
end

function U = surface_layer_(u, dz)
% transport of the top layer: from the surface down to the first sign change
k = find(isfinite(u), 1, 'last'); if isempty(k), U = NaN; return; end
s0 = sign(u(k)); U = 0;
while k >= 1 && isfinite(u(k)) && sign(u(k)) == s0
    U = U + u(k) * dz(k); k = k - 1;
end
end

function a = sq_(a), a = squeeze(double(a)); end

function out = ternary_(c, a, b), if c, out = a; else, out = b; end, end

function tau = tau_from_toml_(label)
% wind_stress of the run from params_paper_sweep.toml (metadata may not hold it)
tau = 0;
p = fullfile(fileparts(mfilename('fullpath')), '..', 'src', 'sweep', 'params_paper_sweep.toml');
if ~isfile(p), return; end
L = splitlines(fileread(p)); inrun = false;
for i = 1:numel(L)
    t = strtrim(L{i});
    if startsWith(t, 'run_label'), inrun = contains(t, ['"' label '"']); end
    if inrun && startsWith(t, 'wind_stress')
        tau = str2double(strtrim(extractAfter(t, '='))); return;
    end
end
end

function v = gatt_(f, name, def)
try, v = double(ncreadatt(f, '/', name)); catch, v = def; end
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));  c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
end
error('no run folder matching "%s" under %s', name, root);
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, def)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
if nargin > 2, d = def; return; end
error('none of {%s} in %s', strjoin(names, ', '), f);
end
