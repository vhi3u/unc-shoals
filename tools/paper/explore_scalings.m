function explore_scalings(varargin)
% explore_scalings(...)   try scaling variants for the shelf-break export, the
% steering under wind and the EKE, all from the caches (ps_theory, steering_test
% CSVs, ps_fields): nothing is recomputed. Not a paper figure: a log to choose from.
%
% A  shelf-break share Q_sb,off / Q_s = A exp(-k d): d from the tip or the
%    ridge end to the shelf break, in km or in Ld_0; fitted on the no-wind,
%    no-slip runs. The wind runs' excess over the fit, against tau and Q_Ek.
% B  steering: Q_s against Q_up at the MEASURED crossing point (does steering
%    hold under wind once the crossing point is right?), and how far the
%    predicted crossing point is off, against tau and v0.
% C  EKE: candidates with fitted constants, rms log10 error of sqrt(EKE):
%      const     one value for all runs
%      shear     C v0^2 delta
%      flush     rho0 H0 EKE = C P L / v0           (P = C_BT + C_BC)
%      drag      rho0 C_d EKE^(3/2) = C P
%      both      P / rho0 = a H0 EKE v0 / L + b C_d EKE^(3/2)   (a, b fitted)
%      free      log EKE = c0 + c1 log P + c2 log v0 + c3 log C_d (no-slip runs)
% Figure plots/<cluster>/explore/explore_scalings{,_wake}.png, 2 x 3.
% Options: as ps_config, and 'eke' ('shelf' or 'wake').

ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'eke', 'shelf'); parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
T = ps_theory(c);
u = T.Properties.UserData; H0 = 26.3; L = u.Lbox; n = height(T);
try, r0 = ps_run(c, c.ref); xbrk = r0.x_line / 1e3; catch, xbrk = 47.5; end
fs = ~cellfun(@isempty, regexp(T.run, '(^|_)fs(_|$)', 'once'));
if strcmp(o.eke, 'wake'), em = T.eke_wake; sfx = '_wake'; else, em = T.eke; sfx = ''; end

% ── steering CSVs and per-run fields ────────────────────────────────────
[xend, xxm, qupm, pin] = deal(nan(n, 1));
D = dir(fullfile(c.cache, 'steering_test', sprintf('steering_test_%s_v*.csv', c.cluster)));
for d = D'
    R = readtable(fullfile(d.folder, d.name), 'TextType', 'char');
    for j = 1:height(R)
        rj = R.run{j};
        k = find(cellfun(@(t) strcmp(rj, t) || endsWith(rj, ['/' t]) || endsWith(rj, ['_' t]), T.run), 1);
        if isempty(k), continue; end
        xend(k) = R.x_end_km(j); xxm(k) = R.xx_meas_km(j); qupm(k) = R.Qup_at_xx_mSv(j);
        p = R.pinned_at_tip(j); if iscell(p), p = strcmpi(p{1}, 'true'); end; pin(k) = double(p);
    end
end
fprintf('explore_scalings: %d steering CSVs; %d runs matched\n', numel(D), nnz(isfinite(xxm)));
Cd = nan(n, 1);
for k = 1:n
    try, q = ps_fields(c, T.run{k}); Cd(k) = q.Cd; catch, end
end

% ── A: shelf-break share ────────────────────────────────────────────────
fr = T.Q ./ T.Qs;
fit = T.tau == 0 & ~fs & fr > 0 & isfinite(fr);
dist = {'tip, km', xbrk - T.x_tip_km; 'tip, Ld', (xbrk - T.x_tip_km) * 1e3 ./ T.Ld0; ...
        'end, km', xbrk - xend; 'end, Ld', (xbrk - xend) * 1e3 ./ T.Ld0};
fprintf('\nA. SHARE Q_sb,off/Q_s = A exp(-k d), fitted on %d no-wind no-slip runs\n', nnz(fit));
fprintf('  %-9s %6s %7s %9s %7s %7s\n', 'd', 'A', 'k', 'e-fold', 'rms', 'R^2');
best = 1; bestr = Inf; P_ = cell(4, 1);
for v = 1:4
    x = dist{v, 2}; ok = fit & isfinite(x);
    if nnz(ok) < 3 || numel(unique(x(ok))) < 2, fprintf('  %-9s too few runs\n', dist{v, 1}); P_{v} = [NaN NaN]; continue; end
    p = polyfit(x(ok), log(fr(ok)), 1); P_{v} = p;
    res = log(fr(ok)) - polyval(p, x(ok)); R2 = 1 - sum(res .^ 2) / sum((log(fr(ok)) - mean(log(fr(ok)))) .^ 2);
    e = sqrt(mean((res / log(10)) .^ 2));
    fprintf('  %-9s %6.3f %7.3f %9.2f %7.3f %7.2f\n', dist{v, 1}, exp(p(2)), -p(1), -1 / p(1), e, R2);
    if e < bestr, bestr = e; best = v; end
end
xb = dist{best, 2}; pb = P_{best};
frf = exp(polyval(pb, xb));
exc = T.Q - frf .* T.Qs;                          % mSv above the fit
fprintf('  best: d = %s. Every run (excess = Q_sb,off - fit x Q_s, mSv):\n', dist{best, 1});
fprintf('  %-14s %6s %3s %6s %6s %6s %6s | %7s %7s %7s\n', 'run', 'tau', 'fs', 'd_tip', 'd_end', 'off/s', 'fit', 'excess', 'QEk', 'QEk_b');
for k = 1:n
    fprintf('  %-14s %6.3f %3d %6.1f %6.1f %6.2f %6.2f | %7.2f %7.2f %7.2f\n', T.run{k}, T.tau(k), fs(k), xbrk - T.x_tip_km(k), ...
            xbrk - xend(k), fr(k), frf(k), exc(k), T.QEk(k), T.QEk_b(k));
end
w = T.tau ~= 0 & isfinite(exc);
if nnz(w) >= 2
    bt = T.tau(w) \ exc(w);
    fprintf('  wind excess ~ %.3g x tau mSv/(N/m^2) (through 0); excess / QEk: %s\n', bt, sprintf('%.2g ', exc(w) ./ T.QEk(w)));
end

% ── B: steering ─────────────────────────────────────────────────────────
fprintf('\nB. STEERING. Q_s against Q_up at the measured crossing point xx_meas (steering holds if equal)\n');
fprintf('  %-14s %6s %6s %4s %6s %6s %6s | %7s %7s %7s\n', 'run', 'tau', 'v0', 'pin', 'x_tip', 'xx_me', 'xx_pr', 'Q_s', 'Qup(me)', 'Qs_prd');
for k = 1:n
    fprintf('  %-14s %6.3f %6.3f %4d %6.1f %6.1f %6.1f | %7.1f %7.1f %7.1f\n', T.run{k}, T.tau(k), T.v0(k), pin(k), T.x_tip_km(k), ...
            xxm(k), T.xx_pred_km(k), T.Qs(k), qupm(k), T.Qs_pred(k));
end
nw = T.tau == 0; wd = T.tau ~= 0;
fprintf('  rms log10: Q_s vs Qup(xx_meas) no wind %.3f, wind %.3f; Q_s vs Qs_pred no wind %.3f, wind %.3f\n', ...
        rmsl_(qupm(nw), T.Qs(nw)), rmsl_(qupm(wd), T.Qs(wd)), rmsl_(T.Qs_pred(nw), T.Qs(nw)), rmsl_(T.Qs_pred(wd), T.Qs(wd)));
fprintf('  xx_pred - xx_meas (km): no wind mean %.2f (sd %.2f); wind %s\n', mean(T.xx_pred_km(nw) - xxm(nw), 'omitnan'), ...
        std(T.xx_pred_km(nw) - xxm(nw), 'omitnan'), sprintf('%.1f ', T.xx_pred_km(wd) - xxm(wd)));

% ── C: EKE ──────────────────────────────────────────────────────────────
P = (T.CBT + T.CBC) / c.rho0;                    % m^3/s^3
ok = em > 0 & isfinite(em);
names = {'const', 'shear', 'flush', 'drag'}; pred = cell(1, 4);
pred{1} = exp(mean(log(em(ok)))) * ones(n, 1);
pred{2} = fit1_(T.v0 .^ 2 .* T.delta, em, ok & T.tau == 0);
pred{3} = fit1_(P * L ./ (H0 * T.v0), em, ok);
g = (P ./ Cd) .^ (2 / 3); g(~(Cd > 0)) = NaN; pred{4} = fit1_(g, em, ok);
% both sinks: P = a H0 v0 / L EKE + b Cd EKE^1.5, a and b by least squares in log EKE
solve = @(ab, k) fzero(@(E) ab(1) * H0 * T.v0(k) / L * E + ab(2) * max(Cd(k), 0) * E ^ 1.5 - P(k), [1e-12 1]);
okb = ok & P > 0 & isfinite(Cd);
J = @(lab) jb_(exp(lab), okb, em, solve);
lab = fminsearch(J, log([1 1]), optimset('Display', 'off'));
ab = exp(lab); eb = nan(n, 1); for k = find(okb)', try, eb(k) = solve(ab, k); catch, end, end
names{end + 1} = 'both'; pred{end + 1} = eb;
% free power law on the no-slip runs
okf = ok & P > 0 & Cd > 0;
X = [ones(nnz(okf), 1), log(P(okf)), log(T.v0(okf)), log(Cd(okf))];
cf = X \ log(em(okf)); ef = nan(n, 1); ef(okf) = exp(X * cf);
names{end + 1} = 'free'; pred{end + 1} = ef;
fprintf('\nC. EKE (%s). rms log10 error of sqrt(EKE), all runs / no slip / no wind; 0.5 x the EKE error\n', o.eke);
for v = 1:numel(names)
    e = pred{v};
    fprintf('  %-6s %6.3f %6.3f %6.3f\n', names{v}, 0.5 * rmsl_(e, em), 0.5 * rmsl_(e(~fs), em(~fs)), 0.5 * rmsl_(e(T.tau == 0), em(T.tau == 0)));
end
fprintf('  both: a = %.3g (flushing), b = %.3g (drag); share of P to drag per run: %s\n', ab, ...
        sprintf('%.2f ', ab(2) * Cd(okb) .* eb(okb) .^ 1.5 ./ P(okb)));
fprintf('  free: EKE ~ P^%.2f v0^%.2f C_d^%.2f (no-slip runs, %d)\n', cf(2:4), nnz(okf));
fprintf('\n  %-14s %6s %6s %8s %8s | %6s', 'run', 'v0', 'C_d', 'P', 'C_BT/BC', 'EKE'); fprintf(' %6s', names{:}); fprintf('\n');
for k = 1:n
    fprintf('  %-14s %6.3f %6.4f %8.2e %8.2f | %6.2f', T.run{k}, T.v0(k), Cd(k), P(k), T.CBT(k) / T.CBC(k), 1e4 * em(k));
    for v = 1:numel(names), fprintf(' %6.2f', 1e4 * pred{v}(k)); end
    fprintf('\n');
end
fprintf('  (EKE cm^2/s^2; P m^3/s^3)\n');

% ── figure ──────────────────────────────────────────────────────────────
c.outdir = fullfile(c.outdir, 'explore'); if ~isfolder(c.outdir), mkdir(c.outdir); end
f = figure('Color', 'w', 'Position', [40 40 1850 1200], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for v = [2 4]
    ax = nexttile(tl); x = dist{v, 2};
    ps_scatter(ax, T, x, fr, S, c, ['d (' dist{v, 1} ')'], 'Q_{sb,off} / Q_s', sprintf('Share, d from the %s', strtok(dist{v, 1}, ',')), ...
               'oneone', false, 'legend', v == 2);
    xs = linspace(0, max(x(isfinite(x))) * 1.1, 50); plot(ax, xs, exp(polyval(P_{v}, xs)), 'k--', 'HandleVisibility', 'off');
    set(ax, 'YScale', 'log'); xlim(ax, [0 xs(end)]);
end
ps_scatter(nexttile(tl), T, T.tau, exc, S, c, '\tau (N m^{-2})', 'Q_{sb,off} - fit Q_s (mSv)', 'Excess over the fit', 'oneone', false);
ps_scatter(nexttile(tl), T, qupm, T.Qs, S, c, 'Q_{up}(x_{x,meas}) (mSv)', 'Q_s, model (mSv)', 'Steering at the measured x_x');
[~, ib] = min(cellfun(@(e) 0.5 * rmsl_(e, em), pred(2:end - 1))); ib = ib + 1;   % best of the physical ones (not 'free')
ps_scatter(nexttile(tl), T, 100 * sqrt(pred{3}), 100 * sqrt(em), S, c, '\surd EKE, flush (cm s^{-1})', '\surd EKE, model (cm s^{-1})', 'flush');
ps_scatter(nexttile(tl), T, 100 * sqrt(pred{ib}), 100 * sqrt(em), S, c, ['\surd EKE, ' names{ib} ' (cm s^{-1})'], '\surd EKE, model (cm s^{-1})', ...
           ['best: ' names{ib}]);
ps_save(f, c, ['explore_scalings' sfx], S);
end

% ═════════════════════════════════════════════════════════════════════════
function e = fit1_(g, em, ok)
ok = ok & g > 0 & isfinite(g);
e = exp(mean(log(em(ok) ./ g(ok)))) * g; e(~(g > 0)) = NaN;
end

function j = jb_(ab, ok, em, solve)
r = [];
for k = find(ok)', try, r(end + 1) = log(solve(ab, k) / em(k)); catch, r(end + 1) = 10; end, end %#ok<AGROW>
j = mean(r .^ 2);
end

function e = rmsl_(t, m)
t = t(:); m = m(:);
ok = isfinite(t) & isfinite(m) & t > 0 & m > 0;
e = sqrt(mean(log10(t(ok) ./ m(ok)) .^ 2));
end
