function explore_scalings(varargin)
% explore_scalings(...)   round 2: try scaling variants from the caches (ps_theory,
% steering_test CSVs, ps_fields); nothing from the model output is re-read.
% Not a paper figure: a log to choose from.
%
% Round 1 (2026-12-14) found: share = Q_sb,off / Q_s ~ exp(-d / 0.83 Ld) with d
% from the ridge END (A = 1.02); wind excess ~ Q_Ek,b; EKE best by flushing
% (rho0 H0 EKE = C P L / v0), drag a 2 % sink; steering under wind overpredicts
% even at the measured crossing point.
%
% A  share: exp(-k d) with A = 1, d from the ridge end, the crossing point, or
%    end and crossing point together; residuals against v0, C_d, tau. Wind
%    excess / Q_Ek,b.
% B  steering: the eps each run needs, eps_req = 1 - h_ridge/H at the measured
%    crossing point (the rule steering_test uses), against v0 and tau, and the
%    share of Q_up(xx_meas) that is steered, Q_s / Q_up(xx_meas).
% C  EKE: flushing with v0, and with the box-mean alongshore speed Vbar
%    (the speed that actually carries the eddies out); P / v0 and P / Vbar per
%    run (constant = the production scales with the flow, EKE set by geometry).
% Figure plots/<cluster>/explore/explore2{,_wake}.png, 2 x 3.
% Options: as ps_config, and 'eke' ('shelf' or 'wake').

ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'eke', 'shelf'); parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
T = ps_theory(c);
u = T.Properties.UserData; H0 = 26.3; L = u.Lbox; n = height(T);
try, r0 = ps_run(c, c.ref); xbrk = r0.x_line / 1e3; catch, xbrk = 47.5; end
fs = ~cellfun(@isempty, regexp(T.run, '(^|_)fs(_|$)', 'once'));
if strcmp(o.eke, 'wake'), em = T.eke_wake; sfx = '_wake'; else, em = T.eke; sfx = ''; end
G = ps_steering(c, T.run);

% per run: C_d, box-mean alongshore speed, eps_req
[Cd, Vb, ereq] = deal(nan(n, 1));
for k = 1:n
    try
        q = ps_fields(c, T.run{k}); r = q.r; Cd(k) = q.Cd;
        ix = q.x < r.x_line; jy = q.y >= c.strip * 1e3 & q.y <= r.Ly - c.strip * 1e3;
        V = q.V(ix, jy); h = q.h(ix, jy); ok = isfinite(V) & h > 0;
        Vb(k) = sum(V(ok)) / sum(h(ok));
    catch err, fprintf('  %s: no fields (%s)\n', T.run{k}, err.message);
    end
    try, ereq(k) = eps_at_(ps_bottom(c, T.run{k}), c, G.xx_meas(k)); catch err, fprintf('  %s: no eps_req (%s)\n', T.run{k}, err.message); end
end

% ── A: share ────────────────────────────────────────────────────────────
fr = T.Q ./ T.Qs;
fit = T.tau == 0 & ~fs & fr > 0 & isfinite(fr);
D = {'end', (xbrk - G.x_end) * 1e3 ./ T.Ld0; 'xx', (xbrk - G.xx_meas) * 1e3 ./ T.Ld0; ...
     'end+xx/2', ((xbrk - G.x_end) + 0.5 * (G.x_end - G.xx_meas)) * 1e3 ./ T.Ld0};
fprintf('\nA. SHARE Q_sb,off/Q_s = exp(-k d), d in Ld_0, fitted on %d no-wind no-slip runs\n', nnz(fit));
fprintf('  %-9s %7s %9s %7s %7s | free: %6s %7s %7s\n', 'd from', 'k', 'e-fold', 'rms', 'R^2', 'A', 'k', 'rms');
K = nan(3, 1);
for v = 1:3
    x = D{v, 2}; ok = fit & isfinite(x);
    K(v) = -(x(ok) \ log(fr(ok)));
    res = log(fr(ok)) + K(v) * x(ok); R2 = 1 - sum(res .^ 2) / sum((log(fr(ok)) - mean(log(fr(ok)))) .^ 2);
    p = polyfit(x(ok), log(fr(ok)), 1); rf = log(fr(ok)) - polyval(p, x(ok));
    fprintf('  %-9s %7.3f %9.2f %7.3f %7.2f | %12.3f %7.3f %7.3f\n', D{v, 1}, K(v), 1 / K(v), rmsl_(exp(-K(v) * x(ok)), fr(ok)), R2, ...
            exp(p(2)), -p(1), sqrt(mean((rf / log(10)) .^ 2)));
end
d = D{1, 2}; shf = exp(-K(1) * d); res = log10(fr ./ shf);
fprintf('  d from the end. Residual log10(share / fit) against v0, C_d, tau; excess Q_sb,off - fit Q_s against Q_Ek,b:\n');
fprintf('  %-14s %6s %6s %6s %6s %6s %6s %7s | %7s %7s %6s\n', 'run', 'tau', 'v0', 'C_d', 'd', 'share', 'fit', 'resid', 'excess', 'QEk_b', 'ratio');
for k = 1:n
    ex = T.Q(k) - shf(k) * T.Qs(k);
    fprintf('  %-14s %6.3f %6.3f %6.4f %6.2f %6.2f %6.2f %7.3f | %7.2f %7.2f %6.2f\n', T.run{k}, T.tau(k), T.v0(k), Cd(k), d(k), ...
            fr(k), shf(k), res(k), ex, T.QEk_b(k), ex / T.QEk_b(k));
end
for vv = unique(T.v0(fit))', s = fit & T.v0 == vv; fprintf('  v0 = %.3f: mean residual %+.3f (%d runs)\n', vv, mean(res(s)), nnz(s)); end
fprintf('  free slip: mean residual %+.3f\n', mean(res(fs & T.tau == 0), 'omitnan'));

% ── B: steering ─────────────────────────────────────────────────────────
eu = min(c.eps * T.v0 / 0.075, 0.99);
fprintf('\nB. STEERING. eps_req = 1 - h_ridge/H at the measured crossing point; eps used = %.3f v0/0.075 (cap 0.99)\n', c.eps);
fprintf('  %-14s %6s %6s %4s %7s %7s %7s | %7s %7s %7s\n', 'run', 'tau', 'v0', 'pin', 'xx_me', 'eps_req', 'eps_use', 'Q_s', 'Qup(me)', 'steered');
for k = 1:n
    fprintf('  %-14s %6.3f %6.3f %4d %7.1f %7.3f %7.3f | %7.1f %7.1f %7.2f\n', T.run{k}, T.tau(k), T.v0(k), G.pinned(k), G.xx_meas(k), ...
            ereq(k), eu(k), T.Qs(k), G.Qup_me(k), T.Qs(k) / G.Qup_me(k));
end
sh = ~T.cape_only & T.tau == 0 & ~fs; ca = T.cape_only & T.tau == 0 & ~fs;
for vv = unique(T.v0)'
    fprintf('  v0 = %.3f: eps_req shoal %.3f, cape %.3f (no wind, no slip; means)\n', vv, mean(ereq(sh & T.v0 == vv), 'omitnan'), ...
            mean(ereq(ca & T.v0 == vv), 'omitnan'));
end
okp = sh & ereq > 0;
if nnz(okp) >= 2, p = polyfit(log(T.v0(okp)), log(ereq(okp)), 1); else, p = [NaN NaN]; end
fprintf('  shoal runs: eps_req ~ v0^%.2f; Q_s / Q_up(xx_meas) no wind %.3f +- %.3f, wind %s\n', p(1), ...
        mean(T.Qs(T.tau == 0) ./ G.Qup_me(T.tau == 0), 'omitnan'), std(T.Qs(T.tau == 0) ./ G.Qup_me(T.tau == 0), 'omitnan'), ...
        sprintf('%.3f ', T.Qs(T.tau ~= 0) ./ G.Qup_me(T.tau ~= 0)));

% ── C: EKE ──────────────────────────────────────────────────────────────
P = (T.CBT + T.CBC) / c.rho0;                    % m^3/s^3
ok = em > 0 & isfinite(em);
names = {'const', 'flush v0', 'flush Vbar', 'free'}; pred = cell(1, 4);
pred{1} = exp(mean(log(em(ok)))) * ones(n, 1);
pred{2} = fit1_(P * L ./ (H0 * T.v0), em, ok);
pred{3} = fit1_(P * L ./ (H0 * abs(Vb)), em, ok);
okf = ok & P > 0 & Vb ~= 0 & isfinite(Vb);
X = [ones(nnz(okf), 1), log(P(okf)), log(abs(Vb(okf)))];
cf = X \ log(em(okf)); ef = nan(n, 1); ef(okf) = exp(X * cf); pred{4} = ef;
fprintf('\nC. EKE (%s). rms log10 error of sqrt(EKE): all / no slip / no wind / wind\n', o.eke);
for v = 1:numel(names)
    e = pred{v}; w = T.tau ~= 0;
    fprintf('  %-10s %6.3f %6.3f %6.3f %6.3f\n', names{v}, 0.5 * rmsl_(e, em), 0.5 * rmsl_(e(~fs), em(~fs)), ...
            0.5 * rmsl_(e(~w), em(~w)), 0.5 * rmsl_(e(w), em(w)));
end
fprintf('  free: EKE ~ P^%.2f Vbar^%.2f (%d runs)\n', cf(2:3), nnz(okf));
fprintf('\n  %-14s %6s %6s %7s %6s | %8s %8s %8s | %6s', 'run', 'tau', 'v0', 'Vbar', 'V/v0', 'P', 'P/v0', 'P/Vbar', 'EKE'); fprintf(' %10s', names{:}); fprintf('\n');
for k = 1:n
    fprintf('  %-14s %6.3f %6.3f %7.4f %6.2f | %8.2e %8.2e %8.2e | %6.2f', T.run{k}, T.tau(k), T.v0(k), Vb(k), Vb(k) / T.v0(k), ...
            P(k), P(k) / T.v0(k), P(k) / abs(Vb(k)), 1e4 * em(k));
    for v = 1:numel(names), fprintf(' %10.2f', 1e4 * pred{v}(k)); end
    fprintf('\n');
end
fprintf('  (Vbar m/s, box mean, > 0 along the inflow; P m^3/s^3; P/v0 m^2/s^2; EKE cm^2/s^2)\n');
nw = T.tau == 0 & ~fs & ~T.cape_only;
fprintf('  P/v0 over the no-wind no-slip shoal runs: %.2e +- %.0f %%; P/Vbar: %.2e +- %.0f %%\n', ...
        mean(P(nw) ./ T.v0(nw)), 100 * std(P(nw) ./ T.v0(nw)) / mean(P(nw) ./ T.v0(nw)), ...
        mean(P(nw) ./ abs(Vb(nw)), 'omitnan'), 100 * std(P(nw) ./ abs(Vb(nw)), 'omitnan') / mean(P(nw) ./ abs(Vb(nw)), 'omitnan'));

% ── figure ──────────────────────────────────────────────────────────────
c.outdir = fullfile(c.outdir, 'explore'); if ~isfolder(c.outdir), mkdir(c.outdir); end
f = figure('Color', 'w', 'Position', [40 40 1850 1200], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);
ps_scatter(ax, T, d, fr, S, c, '(x_{break} - x_{end}) / L_d', 'Q_{sb,off} / Q_s', 'Share, d from the end', 'oneone', false, 'legend', true);
xs = linspace(0, max(d(isfinite(d))) * 1.1, 50); plot(ax, xs, exp(-K(1) * xs), 'k--', 'HandleVisibility', 'off');
set(ax, 'YScale', 'log'); xlim(ax, [0 xs(end)]);
ps_scatter(nexttile(tl), T, T.v0, res, S, c, 'v_0 (m s^{-1})', 'log_{10}(share / fit)', 'Share residual', 'oneone', false);
ps_scatter(nexttile(tl), T, T.v0, ereq, S, c, 'v_0 (m s^{-1})', '\epsilon_{req}', '\epsilon at the measured x_x', 'oneone', false);
ps_scatter(nexttile(tl), T, G.Qup_me, T.Qs, S, c, 'Q_{up}(x_{x,meas}) (mSv)', 'Q_s (mSv)', 'Steered share');
ps_scatter(nexttile(tl), T, 100 * sqrt(pred{2}), 100 * sqrt(em), S, c, '\surd EKE, flush v_0 (cm s^{-1})', '\surd EKE, model (cm s^{-1})', 'flush v_0');
ps_scatter(nexttile(tl), T, 100 * sqrt(pred{3}), 100 * sqrt(em), S, c, '\surd EKE, flush V (cm s^{-1})', '\surd EKE, model (cm s^{-1})', 'flush V_{bar}');
ps_save(f, c, ['explore2' sfx], S);
end

% ═════════════════════════════════════════════════════════════════════════
function e = eps_at_(p, c, xx)
% 1 - h_ridge / H at x = xx (km): H at the inflow row, h_ridge the shallowest
% depth over y0 -+ b (0 on land), as ps_theory's steering APE
if ~isfinite(xx), e = NaN; return; end
H = max(-capeprofile_bottom(xx, c.strip + 1, p), 0);
b = p.cape_length / tand(p.cape_angle);
ys = linspace(p.y0 - b, p.y0 + b, 401);
hr = min(max(-capeprofile_bottom(xx * ones(size(ys)), ys, p), 0));
e = 1 - hr / max(H, 1e-3);
end

function e = fit1_(g, em, ok)
ok = ok & g > 0 & isfinite(g);
e = exp(mean(log(em(ok) ./ g(ok)))) * g; e(~(g > 0)) = NaN;
end

function e = rmsl_(t, m)
t = t(:); m = m(:);
ok = isfinite(t) & isfinite(m) & t > 0 & m > 0;
e = sqrt(mean(log10(t(ok) ./ m(ok)) .^ 2));
end
