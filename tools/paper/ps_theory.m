function T = ps_theory(c, varargin)
% T = ps_theory(c, ...)   theory against model, per run, for pf_theory
%
% One row per run of the sweeps (shoal runs and cape-only twins), time means
% over c.span. Cached in c.cache/theory.mat (ape_wedge and steering_test are
% slow); 'refresh' via c.refresh.
%
% MODEL
%   eke      shelf-mean EKE (ps_fields: x < 47.5 km, between the strips), m^2/s^2
%   Q        offshore export through the shelf break x = 47.5 km (Q_sb,off), mSv
%   APE      measured (sorted, Lorenz) APE per unit alongshore length,
%            ape_wedge on the shelf box, mean of the windows in c.span, m^4/s^2
%
% EKE THEORY: Zhao et al. Eq. 7 per unit volume of the shelf box,
%     EKE = a (1 + c s)^n (APE / A_box) / (1 + b R)
% with Zhao's regime coefficients (a n c b: no wind 0.086 1 8 0; upwelling
% 0.490 -1 2 0), s = alpha N / f (alpha = (H0 + Z_s) / L_s, 0 for cape only),
% R = C_d u_b / (f H0) with the diagnosed near-bottom rms speed u_b. Three
% APEs:
%   meas     the measured APE (a test of Eq. 7 alone, not a prediction)
%   eq8      Zhao's Eq. 8, C8 g'_0 H0^2 Ld_0, from the initial profile
%   steer    steering: inshore of the crossing point x_x the ridge is a wall
%            and lifts the upstream water by its height, eta(x) = H(x) - h_ridge(x):
%                APE = Cst 1/2 N0^2 int_{x_tip}^{x_x} eta^2 H dx
%            H the depth at the inflow row, h_ridge the shallowest depth over
%            y0 -+ b (0 on land), N0^2 = g'_0 / H0, x_x the predicted crossing
%            point. Geometry, the initial profile and eps only: a prediction.
%   C8 and Cst are each ONE constant, fitted (log mean) to the measured APE of
%   the unforced runs; their spread over those runs is printed (near-constant
%   = the scaling holds).
% Q THEORY: Q = Q_s,pred + Q_Ek + Q_eddy
%   Q_s,pred  steering_test's prediction Q_up(x_x), eps = c.eps (x v0 / 0.075
%             with 'eps_v0', true: eps = gamma Ro_h and Ro_h scales with v0)
%   Q_Ek      tau L / (rho0 f), L between the strips
%   Q_eddy    Zhao Eq. 5, ce f L Ld EKE / g' with that variant's EKE (g'_h,
%             Ld_h for meas; g'_0, Ld_0 for eq8 and steer), ce = 'ce' (1.1)
% ENERGY (per run, for the shear theory in pf_theory and the log):
%   eke_wake  depth-mean EKE, volume mean over the wake box: x < x_line,
%             y0 .. y0 + 40 km (m^2/s^2)
%   CBT, CBC  barotropic and baroclinic conversions to EKE (ps_energy, band
%             y0 .. Ly - strip), mean over x < x_line (W/m^2)
%   delta     the obstacle's height as a fraction of the shelf depth,
%             1 + Z_s / H0 (1 for cape only: the cape reaches the surface)
% Q_s       the model's steered transport, flank-gate peak (ps_fields), mSv
% QEk_b     Ekman transport over the flank gate's length b, tau b / (rho0 f), mSv
% Options: 'eps_v0' (true), 'ce' (1.1).

ip = inputParser; addParameter(ip, 'eps_v0', true); addParameter(ip, 'ce', 1.1); parse(ip, varargin{:}); o = ip.Results;
cf = fullfile(c.cache, 'theory.mat');
key = struct('ver', 5, 'span', c.span, 'eps', c.eps, 'eps_v0', o.eps_v0, 'ce', o.ce);   % ver: bump to rebuild old caches (5: C_BC with the model's linear EOS)
if ~c.refresh && isfile(cf)
    L = load(cf); if isequal(L.key, key), T = L.T; report_(T); return; end
end

% ── runs ────────────────────────────────────────────────────────────────
labs = {}; grp = {};
for k = 1:numel(c.sweeps)
    s = c.sweeps(k);
    for L = [s.labels, s.twins]
        if ~isempty(L{1}) && ~ismember(L{1}, labs), labs{end + 1} = L{1}; grp{end + 1} = s.key; end %#ok<AGROW>
    end
end
n = numel(labs);
F = cell(1, n); ok = true(1, n);
for k = 1:n
    try, F{k} = ps_fields(c, labs{k}); catch err, fprintf('ps_theory: %s skipped (%s)\n', labs{k}, err.message); ok(k) = false; end
end
labs = labs(ok); grp = grp(ok); F = F(ok); n = numel(labs);
r0 = F{1}.r; Lbox = r0.Ly - 2 * c.strip * 1e3; H0 = 26.3; f = c.f;

% ── measured APE: ape_wedge on each window in the span, averaged ─────────
fld = {'APE_sorted', 'g_prime_h', 'g_prime_0', 'A_box', 'tilt'};
acc = struct(); for q = fld, acc.(q{1}) = zeros(1, n); end
for w = r0.use(:)'
    A = ape_wedge(c.cluster, 'sweep_root', c.root, 'y_box', [c.strip, r0.Ly / 1e3 - c.strip], ...
                  'x_g_range', [5 45], 'window', w, 'figures', false, 'outdir', c.cache);
    al = strrep(A.labels, 'sweep_', '');
    for k = 1:n
        j = find(strcmp(al, labs{k}) | endsWith(al, ['_' labs{k}]), 1);
        for q = fld
            v = NaN; if ~isempty(j), v = A.(q{1})(j); end
            acc.(q{1})(k) = acc.(q{1})(k) + v / numel(r0.use);
        end
    end
end

% ── steering: predicted crossing point and Q_s, eps per v0 ────────────────
v0 = cellfun(@(q) q.r.v0, F);
aux = fullfile(c.cache, 'steering_test'); if ~isfolder(aux), mkdir(aux); end
[xx, xtip, Qsp] = deal(nan(1, n));
for vv = unique(v0)
    e = c.eps; if o.eps_v0, e = c.eps * vv / 0.075; end
    sel = find(v0 == vv);
    S = steering_test(strcat(c.cluster, '/', labs(sel)), 'root', c.root, 'last', diff(c.span), 'strip', c.strip, ...
                      'eps', min(e, 0.99), 'name', sprintf('%s_v%g', c.cluster, vv), 'outdir', aux);
    for k = sel
        j = find(strcmp(S.run, labs{k}) | endsWith(S.run, ['_' labs{k}]) | endsWith(S.run, ['/' labs{k}]), 1);
        if isempty(j), continue; end
        xx(k) = S.xx_pred_km(j); xtip(k) = S.x_tip_km(j); Qsp(k) = S.Qs_pred_mSv(j);
    end
end

% ── per run ─────────────────────────────────────────────────────────────
gp0 = acc.g_prime_0; N0 = sqrt(gp0 / H0); Ld0 = sqrt(gp0 * H0) / f;
[raw_st, raw_8, s_, R_, tau, ewk, cbt, cbc, dlt, Qsm, QEkb] = deal(nan(1, n));
coef = zeros(n, 4);
for k = 1:n
    q = F{k}; p = ps_bottom(c, labs{k});
    raw_st(k) = steer_ape_(p, c, xtip(k), xx(k), N0(k));
    raw_8(k) = gp0(k) * H0 ^ 2 * Ld0(k);
    al = 0; if ~q.r.iscape && q.r.Ls_km > 0, al = (H0 + q.r.Zs) / (q.r.Ls_km * 1e3); end
    s_(k) = al * N0(k) / f;
    R_(k) = q.Cd * q.ub / (f * H0);
    tau(k) = q.r.tau;
    if tau(k) > 0, coef(k, :) = [0.490, -1, 2, 0]; else, coef(k, :) = [0.086, 1, 8, 0]; end
    r = q.r;
    if r.iscape, dlt(k) = 1; else, dlt(k) = 1 + r.Zs / H0; end
    Qsm(k) = q.Qs;
    QEkb(k) = r.tau * r.b / (c.rho0 * f) / 1e3;
    % wake box: x < x_line, y0 .. y0 + 40 km, depth-mean EKE weighted by depth
    ix = q.x < r.x_line; jy = q.y >= r.y0 & q.y <= r.y0 + 40e3;
    Hh = q.h(ix, jy); Eb = q.eke_bar(ix, jy); okb = isfinite(Eb) & Hh > 0;
    ewk(k) = sum(Eb(okb) .* Hh(okb)) / sum(Hh(okb));
    try
        e = ps_energy(c, labs{k}, [r.y0 / 1e3, r.Ly / 1e3 - c.strip]);
        sh = e.x < r.x_line;
        cbt(k) = mean(e.CBT(sh), 'omitnan'); cbc(k) = mean(e.CBC(sh), 'omitnan');
    catch err
        fprintf('ps_theory: %s no conversions (%s)\n', labs{k}, err.message);
    end
end
ape = acc.APE_sorted; unf = tau == 0 & isfinite(ape) & ape > 0;
% fit over the unforced runs where the scaling is non-zero: a run whose
% predicted crossing point is not offshore of the tip has steering APE 0
% (no blocking predicted), and would make the fit infinite
u8 = unf & raw_8 > 0; ust = unf & raw_st > 0;
C8 = exp(mean(log(ape(u8) ./ raw_8(u8)), 'omitnan'));
Cst = exp(mean(log(ape(ust) ./ raw_st(ust)), 'omitnan'));
zst = labs(unf & ~(raw_st > 0));
if ~isempty(zst), fprintf('ps_theory: steering APE 0 (crossing point not offshore of the tip), left out of the fit: %s\n', strjoin(zst, ', ')); end
% (rows first: in MATLAB .^ and ' share one precedence, left to right, so
% x .^ coef(:, 2)' would be (x .^ coef(:, 2))', an n x n matrix)
ca = coef(:, 1)'; cn = coef(:, 2)'; cc = coef(:, 3)'; cb = coef(:, 4)';
eq7 = @(base) ca .* (1 + cc .* s_) .^ cn .* base ./ (1 + cb .* R_);
E.meas = eq7(ape ./ acc.A_box); E.eq8 = eq7(C8 * raw_8 ./ acc.A_box); E.steer = eq7(Cst * raw_st ./ acc.A_box);
gph = acc.g_prime_h; Ldh = sqrt(gph * H0) / f;
QEk = cellfun(@(q) q.QEk, F);
Qe.meas = o.ce * f * Lbox * Ldh .* E.meas ./ gph / 1e3;
Qe.eq8 = o.ce * f * Lbox * Ld0 .* E.eq8 ./ gp0 / 1e3;
Qe.steer = o.ce * f * Lbox * Ld0 .* E.steer ./ gp0 / 1e3;

T = table(labs', grp', cellfun(@(q) q.r.iscape, F)', tau', v0', ...
    cellfun(@(q) q.eke_shelf, F)', cellfun(@(q) q.Qsb_off, F)', ape', acc.A_box', ...
    (C8 * raw_8)', (Cst * raw_st)', s_', R_', xtip', xx', Qsp', QEk', ...
    E.meas', E.eq8', E.steer', Qe.meas', Qe.eq8', Qe.steer', ...
    ewk', cbt', cbc', dlt', Qsm', QEkb', gp0', Ld0', ...
    'VariableNames', {'run', 'sweep', 'cape_only', 'tau', 'v0', 'eke', 'Q', 'APE', 'A_box', 'APE_eq8', 'APE_steer', ...
    's', 'R', 'x_tip_km', 'xx_pred_km', 'Qs_pred', 'QEk', 'eke_meas', 'eke_eq8', 'eke_steer', ...
    'Qeddy_meas', 'Qeddy_eq8', 'Qeddy_steer', 'eke_wake', 'CBT', 'CBC', 'delta', 'Qs', 'QEk_b', 'gp0', 'Ld0'});
T.Properties.UserData = struct('Lbox', Lbox, 'f', f, 'C8', C8, 'Cst', Cst, 'ce', o.ce, 'eps', c.eps, 'eps_v0', o.eps_v0, ...
    'spread8', ape(unf) ./ (C8 * raw_8(unf)), 'spreadst', ape(unf) ./ (Cst * raw_st(unf)), 'unforced', {labs(unf)});
save(cf, 'T', 'key');
report_(T);
end

% ═════════════════════════════════════════════════════════════════════════
function a = steer_ape_(p, c, xtip, xx, N0)
% 1/2 N0^2 int_{x_tip}^{x_x} eta^2 H dx, per unit alongshore length (m^4/s^2)
if ~isfinite(xtip) || ~isfinite(xx) || xx <= xtip, a = 0; return; end
xs = linspace(xtip, xx, 400);
H = -capeprofile_bottom(xs, (c.strip + 1) * ones(size(xs)), p); H = max(H, 0);
b = p.cape_length / tand(p.cape_angle);
ys = linspace(p.y0 - b, p.y0 + b, 401);
[X, Y] = ndgrid(xs, ys);
hr = min(max(-capeprofile_bottom(X, Y, p), 0), [], 2)';
eta = max(H - hr, 0);
a = 0.5 * N0 ^ 2 * trapz(xs * 1e3, eta .^ 2 .* H);
end

function report_(T)
u = T.Properties.UserData;
fprintf('\nps_theory: C8 = %.3g, Cst = %.3g (fitted on %d unforced runs); eps = %.3g%s; ce = %.2g\n', ...
    u.C8, u.Cst, numel(u.unforced), u.eps, repmat(' x v0/0.075', 1, u.eps_v0), u.ce);
fprintf('  measured APE / scaling over the unforced runs (1 = the scaling holds):\n');
fprintf('  %-14s %8s %8s\n', 'run', 'Eq. 8', 'steer');
for k = 1:numel(u.unforced), fprintf('  %-14s %8.2f %8.2f\n', u.unforced{k}, u.spread8(k), u.spreadst(k)); end
fprintf('\n  %-14s %6s %5s %9s %9s %9s %9s | %7s %7s %7s %7s %7s\n', 'run', 'tau', 'cape', 'EKE', 'meas', 'eq8', 'steer', ...
    'Q', 'Qs', 'QEk', 'Qe_st', 'xx');
for k = 1:height(T)
    fprintf('  %-14s %6.3f %5d %9.2e %9.2e %9.2e %9.2e | %7.1f %7.1f %7.1f %7.2f %7.1f\n', T.run{k}, T.tau(k), T.cape_only(k), ...
        T.eke(k), T.eke_meas(k), T.eke_eq8(k), T.eke_steer(k), T.Q(k), T.Qs_pred(k), T.QEk(k), T.Qeddy_steer(k), T.xx_pred_km(k));
end
fprintf('  (EKE m^2/s^2: model, then Eq. 7 with the measured, Eq. 8 and steering APE; Q mSv)\n');

fprintf('\n  TRANSPORT BUDGET (mSv). Flank gate: model Q_s against Q_s,pred + Q_Ek,b (tau b / rho0 f).\n');
fprintf('  Shelf break: model Q_sb,off against Q_s,pred + Q_Ek (whole coast) + Q_eddy (Eq. 5, per APE).\n');
fprintf('  %-14s %7s %7s %7s | %7s %7s %7s %7s %7s %6s\n', 'run', 'Q_s', 'Qs_prd', 'QEk_b', ...
    'Qsb_off', 'QEk', 'Qe_mea', 'Qe_eq8', 'Qe_st', 'off/s');
for k = 1:height(T)
    fprintf('  %-14s %7.1f %7.1f %7.1f | %7.1f %7.1f %7.2f %7.2f %7.2f %6.2f\n', T.run{k}, T.Qs(k), T.Qs_pred(k), T.QEk_b(k), ...
        T.Q(k), T.QEk(k), T.Qeddy_meas(k), T.Qeddy_eq8(k), T.Qeddy_steer(k), T.Q(k) / T.Qs(k));
end
fprintf('  (off/s: Q_sb,off / Q_s, the share of the steered water that leaves at the shelf break)\n');

fprintf('\n  ENERGY. EKE (cm^2/s^2): shelf mean and wake box; conversions to EKE, mean over x < x_line (mW/m^2)\n');
fprintf('  %-14s %6s %6s %8s %8s %8s %8s %6s\n', 'run', 'v0', 'delta', 'EKE_sh', 'EKE_wk', 'C_BT', 'C_BC', 'BT/BC');
for k = 1:height(T)
    fprintf('  %-14s %6.3f %6.2f %8.2f %8.2f %8.3f %8.3f %6.1f\n', T.run{k}, T.v0(k), T.delta(k), 1e4 * T.eke(k), ...
        1e4 * T.eke_wake(k), 1e3 * T.CBT(k), 1e3 * T.CBC(k), T.CBT(k) / T.CBC(k));
end
fprintf('  (C_BT >> C_BC: shear (barotropic) instability feeds the eddies, not the APE)\n');
end
