function R = explore_zhao_fit(varargin)
% R = explore_zhao_fit(...)   Zhao et al.'s EKE and offshore-flux theory, refitted to our runs
%
% Not a paper figure: a log and one figure, Zhao et al.'s Section 3d procedure
% applied to the paper runs (each run once, from ps_theory's per-run table;
% nothing new is read beyond what ps_theory caches).
%
% ZHAO ET AL. (Sec. 3d, after Brink 2024):
%   Eq. 7   EKE_D = a (1 + c s)^n APE_D / (1 + b R)
%           EKE_D = EKE H0 Ld (EKE the shelf-mean specific EKE, m^2/s^2), so per
%           unit volume EKE = a (1 + c s)^n / (1 + b R) * APE_D / (H0 Ld)
%   Eq. 8   APE_D = g' H0^2 Ld / 6 (a triangular wedge; no fitted constant), so
%           APE_D / (H0 Ld) = g' H0 / 6
%   s = alpha N / f, the slope Burger number (alpha = (H0 + Z_S) / L_S, the
%       shoal's slope, as in ps_theory); R = C_d u_b / (f H0) with the
%       diagnosed near-bottom rms speed u_b (Zhao fix u_b = 0.2 m/s; with it R
%       is one number for all our runs)
%   a, b, c, n fitted per wind regime (no wind, upwelling, downwelling), as Zhao
%   did, by least squares in log EKE. Here a wind regime's runs all have the
%   reference shoal, so s is one number in each: its c and n cannot be
%   fitted, and only a and b are (c, n from the no-wind fit).
%   Eq. 5   Q = Q_eddy + Q_Ek,  Q_eddy = c_e f L Ld EKE / g',  Q_Ek = tau L / (rho0 f)
%           c_e = 1.1 (Zhao) and fitted; L the box length between the strips,
%           against the model's offshore transport through the shelf break
%           (ps_theory Q, Q_sb,off).
% g' = g'_0 and Ld = Ld_0 from the initial profile over the shelf depth (as
% ps_theory). They are the same in every run (one stratification, one shelf),
% so Eq. 8 gives every run the same APE: the theory separates our runs only
% through s and R. To show what a run-dependent APE adds, every fit is also
% done with the measured APE (ps_theory: sorted APE of the shelf box over its
% wet cross-section) in place of Eq. 8.
%
% ZHAO'S CODE AS IT IS (their transporttheory.m, sent 2026-12-27): the
% constants are not fitted there but set by hand per regime (the "fixed" values
% below), alpha is the bottom slope under the current (0.02 there; here the
% coastal ramp) and U_b = 0.2 m/s; printed first. With those, s, R and the
% Eq. 8 APE are one number each across our runs: one EKE per wind regime.
% FITS (the paper's "fitted following Brink 2024"), with our s (the shoal's
% slope) and R (diagnosed u_b), each with Eq. 8 and with the measured APE:
%   fixed    the regime coefficients of our earlier scripts (check_eke_theory:
%            no wind 0.086, 1, 8, 0; upwelling 0.490, -1, 2, 0; downwelling
%            0.110, 1, 2, 0.2), nothing fitted
%   one set  a, b, c, n, one set for all runs (4 constants)
%   regime   Zhao's way: no wind a, b, c, n; upwelling a, b; downwelling a, b
%            (8 constants)
% With s over a narrow range, (1 + c s)^n can be matched by many (c, n) pairs:
% the fitted predictions are well determined, c and n on their own are not
% (a synthetic test with c 6, n 1.2 came back c 1.5, n 3.0 at R^2 1.00).
% Skill: R^2 of sqrt(EKE) (Zhao's measure, linear), R^2 of log EKE, both in
% sample and leave-one-out (each run predicted by constants fitted without it).
%
% Writes plots/<cluster>/explore/explore_zhao_fit.png: (a) sqrt(EKE), Eq. 8
% APE, regime fit; (b) the same with the measured APE; (c) offshore transport,
% Eq. 5 with (a)'s EKE and the fitted c_e. The wind runs (10-13 and 6-7) are
% the old ones, with the transport pinned at the y boundaries: provisional.
% Returns the per-run table. Options: as ps_config, and 'wind' (false: the
% no-wind runs only, the shoal and inflow sweeps; then the fits are a alone and
% a, b with Zhao's no-wind c = 8, n = 1, and all four, and the figure shows the
% four-constant fit).

% 'wind' (false): include the wind runs. Off while the wind runs are being
% redone (their boundaries pinned the transport): then only the no-wind runs,
% the shoal (bathymetry) and inflow sweeps, are fitted.
iw = find(strcmpi(varargin(1:2:end), 'wind'), 1);
wind = false; if ~isempty(iw), wind = varargin{2 * iw}; varargin(2 * iw - 1:2 * iw) = []; end
c = ps_config(varargin{:}); S = ps_style();
T = ps_theory(c);
T = T(~T.cape_only, :);
if ~wind, T = T(T.tau == 0, :); end
n = height(T);
f = c.f; Lbox = T.Properties.UserData.Lbox;
gp = T.gp0; Ld = T.Ld0; H0 = (Ld .* f) .^ 2 ./ gp;          % ps_theory's H0 (Ld0 = sqrt(g'_0 H0) / f)
y = T.eke; s = T.s; Rr = T.R; tau = T.tau;
rg = sign(tau);                                              % 0 no wind, 1 upwelling, -1 downwelling
base = struct('eq8', gp .* H0 / 6, 'meas', T.APE ./ T.A_box);
names = {'eq8', 'Eq. 8 APE'; 'meas', 'measured APE'};

fprintf('\n════ ZHAO ET AL. EKE THEORY, REFITTED (%d runs: %d no wind, %d upwelling, %d downwelling%s) ════\n', ...
        n, sum(rg == 0), sum(rg > 0), sum(rg < 0), repmat('; wind runs left out', 1, ~wind));
fprintf('  g''_0 %.3g .. %.3g m/s^2, H0 %.1f m, Ld_0 %.2f km (Eq. 8 APE per volume g''H0/6 = %.3g .. %.3g m^2/s^2)\n', ...
        min(gp), max(gp), mean(H0), mean(Ld) / 1e3, min(base.eq8), max(base.eq8));
fprintf('  %-28s %6s %8s %7s %7s %10s %10s %10s\n', 'run', 'tau', 'v0', 's', 'R', 'EKE', 'eq8/vol', 'meas/vol');
for k = 1:n
    fprintf('  %-28s %6.2f %8.3f %7.3f %7.4f %10.3e %10.3e %10.3e\n', T.run{k}, tau(k), T.v0(k), s(k), Rr(k), ...
            y(k), base.eq8(k), base.meas(k));
end
fprintf('  (EKE and APE per unit volume, m^2/s^2; R with the diagnosed u_b)\n');

% ── Zhao's code as it is (transporttheory.m) ───────────────────────────
% Their fixed regime constants, Eq. 8 APE, s = alpha N / f with alpha the bottom
% slope under the current (here the coastal ramp, |Z_sh| / shoreface_L) and
% N = sqrt(g'_0 / H0), R = C_d U_b / (f H0) with C_d = 2.5e-3 and U_b = 0.2 m/s;
% Q = Q_Ek + 1.1 f L Ld EKE / g' with EKE per unit volume (their script puts
% EKE_D = EKE H0 Ld there, which is not a volume flux; the paper's Eq. 5a is
% per unit volume).
TB = read_sweep_table(c.toml); tl_ = {TB.run_label};
alr = nan(n, 1);
for k = 1:n
    j = find(strcmp(tl_, T.run{k}), 1);
    if ~isempty(j) && isfield(TB(j), 'Zsh') && isfield(TB(j), 'shoreface_L'), alr(k) = abs(TB(j).Zsh) / TB(j).shoreface_L; end
end
sz = alr .* sqrt(gp ./ H0) / f; Rz = 2.5e-3 * 0.2 ./ (f * H0);
yz = fixed_(base.eq8, sz, Rz, rg);
Qz0 = 1.1 * f * Lbox * Ld .* yz ./ gp / 1e3 + T.QEk;
R.eke_zhao_code = yz; R.Q_zhao_code = Qz0;
fprintf('\n  ZHAO''S CODE AS IT IS: fixed constants, Eq. 8 APE, alpha = ramp slope %s, U_b = 0.2 m/s\n', ...
        sprintf('%.2g ', unique(alr(isfinite(alr)))'));
fprintf('  s = %s, R = %s: one EKE per wind regime\n', sprintf('%.3g ', unique(round(sz(isfinite(sz)), 4))'), ...
        sprintf('%.3g ', unique(round(Rz(isfinite(Rz)), 5))'));
fprintf('  sqrt(EKE): R^2 = %.2f, rms log10 EKE %.3f;  Q (c_e 1.1): R^2 = %.2f\n', r2_(sqrt(y), sqrt(yz)), ...
        sqrt(mean((log10(yz) - log10(y)) .^ 2, 'omitnan')), r2_(T.Q, Qz0));
fprintf('  %-28s %8s %8s %8s %8s\n', 'run', 'model', 'theory', 'model Q', 'theory Q');
for k = 1:n
    fprintf('  %-28s %8.2f %8.2f %8.1f %8.1f\n', T.run{k}, 100 * sqrt(y(k)), 100 * sqrt(yz(k)), T.Q(k), Qz0(k));
end
fprintf('  (sqrt(EKE) cm/s, Q mSv)\n');

% ── the fits ──────────────────────────────────────────────────────────
M = struct('key', {}, 'name', {}, 'np', {}, 'pred', {}, 'p0', {}, 'str', {});
M(end + 1) = struct('key', 'fixed', 'name', 'fixed (earlier scripts)', 'np', 0, ...
                    'pred', @(p, b) fixed_(b, s, Rr, rg), 'p0', [], 'str', @(p) 'no constant fitted');
M(end + 1) = struct('key', 'a', 'name', 'a (Zhao no-wind c n b)', 'np', 1, ...
                    'pred', @(p, b) exp(p(1)) * b .* (1 + 8 * s) ./ (1 + 0 * Rr), 'p0', log(0.1), ...
                    'str', @(p) sprintf('a %.3g (c 8, n 1, b 0)', exp(p(1))));
M(end + 1) = struct('key', 'ab', 'name', 'a b (Zhao no-wind c n)', 'np', 2, ...
                    'pred', @(p, b) exp(p(1)) * b .* (1 + 8 * s) ./ (1 + 100 ./ (1 + exp(-p(2))) .* Rr), ...
                    'p0', [log(0.1), 0], 'str', @(p) sprintf('a %.3g, b %.3g (c 8, n 1)', exp(p(1)), 100 / (1 + exp(-p(2)))));
M(end + 1) = struct('key', 'one', 'name', 'one set a b c n', 'np', 4, ...
                    'pred', @(p, b) form_(p(1:4), b, s, Rr), 'p0', [log(0.1), 0, 0, 0.3], 'str', @(p) coef_str_(p(1:4)));
M(end + 1) = struct('key', 'regime', 'name', 'per regime (Zhao)', 'np', 8, ...
                    'pred', @(p, b) regime_(p, b, s, Rr, rg), 'p0', [log(0.1), 0, 0, 0.3, log(0.1), 0, log(0.1), 0], ...
                    'str', @(p) regime_str_(p));
if ~any(rg ~= 0), M = M(~strcmp({M.key}, 'regime')); end      % one regime: the same as 'one set'
fk = 'one'; if any(rg ~= 0), fk = 'regime'; end                % the fit shown: Zhao's (all four constants per regime)
R = T(:, {'run', 'sweep', 'tau', 'v0', 'eke', 's', 'R', 'Q', 'QEk'});
res = struct();
fprintf('\n  %-14s %-24s %3s | %7s %7s | %7s %7s | %6s\n', 'APE', 'coefficients', 'k', 'R2 sqrt', 'LOO', 'R2 log', 'LOO', 'rms10');
for a = 1:size(names, 1)
    b = base.(names{a, 1});
    for m = 1:numel(M)
        use = isfinite(y) & y > 0 & isfinite(b) & b > 0 & isfinite(s) & isfinite(Rr);
        p = fit_(M(m), y, b, use);
        yh = M(m).pred(p, b);
        yl = nan(n, 1);
        if M(m).np > 0
            for i = find(use)'
                mk = use; mk(i) = false;
                if ~identifiable_(M(m).key, M(m).np, rg, mk), continue; end
                pi_ = fit_(M(m), y, b, mk); yi = M(m).pred(pi_, b); yl(i) = yi(i);
            end
        end
        r = struct('p', p, 'yh', yh, 'yl', yl, 'r2', r2_(sqrt(y), sqrt(yh)), 'r2l', r2_(log(y), log(yh)), ...
                   'loo', r2_(sqrt(y), sqrt(yl)), 'lool', r2_(log(y), log(yl)), ...
                   'rms', sqrt(mean((log10(yh) - log10(y)) .^ 2, 'omitnan')));
        res.(names{a, 1}).(M(m).key) = r;
        R.([names{a, 1} '_' M(m).key]) = yh;
        fprintf('  %-14s %-24s %3d | %7.2f %7s | %7.2f %7s | %6.3f   %s\n', names{a, 2}, M(m).name, M(m).np, r.r2, ...
                num_(r.loo), r.r2l, num_(r.lool), r.rms, M(m).str(p));
    end
end
fprintf(['  (R2 sqrt: of sqrt(EKE), Zhao''s measure (0.79 in their runs); LOO: each run predicted by\n' ...
         '   constants fitted without it, "-" where it cannot be (a regime left with fewer runs than its\n' ...
         '   constants); rms10: rms error of log10 EKE, 0.1 is about 25%%)\n']);

fprintf('\n  PER RUN, sqrt(EKE) (cm/s): model and the "%s" fit\n', M(strcmp({M.key}, fk)).name);
fprintf('  %-28s %8s %8s %8s %8s %8s\n', 'run', 'model', 'eq8', 'eq8 LOO', 'meas', 'meas LOO');
for k = 1:n
    fprintf('  %-28s %8.2f %8.2f %8.2f %8.2f %8.2f\n', T.run{k}, 100 * sqrt(y(k)), 100 * sqrt(res.eq8.(fk).yh(k)), ...
            100 * sqrt(res.eq8.(fk).yl(k)), 100 * sqrt(res.meas.(fk).yh(k)), 100 * sqrt(res.meas.(fk).yl(k)));
end

% ── Eq. 5: offshore transport ──────────────────────────────────────────
E = res.eq8.(fk).yh;
Qe1 = f * Lbox * Ld .* E ./ gp / 1e3;                        % mSv per unit c_e
Qm = T.Q; QEk = T.QEk; ok = isfinite(Qm) & isfinite(Qe1) & isfinite(QEk);
ce = sum(Qe1(ok) .* (Qm(ok) - QEk(ok))) / sum(Qe1(ok) .^ 2); % least squares, Q - Q_Ek = c_e Qe1
Qz = 1.1 * Qe1 + QEk; Qf = ce * Qe1 + QEk;
R.Q_zhao = Qz; R.Q_fit = Qf;
fprintf('\n  EQ. 5, OFFSHORE TRANSPORT (mSv), with the Eq. 8 "%s" fit''s EKE, against the model''s Q_sb,off\n', M(strcmp({M.key}, fk)).name);
fprintf('  c_e = 1.1 (Zhao): R^2 = %.2f;  c_e fitted = %.2f: R^2 = %.2f\n', r2_(Qm, Qz), ce, r2_(Qm, Qf));
fprintf('  %-28s %8s %8s %8s %8s %8s\n', 'run', 'model Q', 'Q_Ek', 'Qeddy1.1', 'Q 1.1', 'Q fit');
for k = 1:n
    fprintf('  %-28s %8.1f %8.1f %8.2f %8.1f %8.1f\n', T.run{k}, Qm(k), QEk(k), 1.1 * Qe1(k), Qz(k), Qf(k));
end
fprintf(['  (Zhao''s Q has no transport steered by the shoal or carried by its standing meander:\n' ...
         '   both are mean-flow routes of a shoal, which a uniform shelf does not have)\n']);

% ── figure ──────────────────────────────────────────────────────────
fg = figure('Color', 'w', 'Position', [40 40 1800 640], 'Visible', 'off');
tl = tiledlayout(fg, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl); r = res.eq8.(fk);
ps_scatter(ax, T, sqrt(r.yh), sqrt(y), S, c, 'Theory \surdEKE (m s^{-1})', 'Model \surdEKE (m s^{-1})', ...
           '(a) Eq. 8 APE', 'legend', true);
lg = findobj(fg, 'Type', 'Legend'); if ~isempty(lg), set(lg, 'Location', 'southeast'); end
text(ax, 0.05, 0.92, sprintf('R^2 = %.2f', r.r2), 'Units', 'normalized', 'FontSize', S.fs);
ax = nexttile(tl); r = res.meas.(fk);
ps_scatter(ax, T, sqrt(r.yh), sqrt(y), S, c, 'Theory \surdEKE (m s^{-1})', 'Model \surdEKE (m s^{-1})', ...
           '(b) Measured APE');
text(ax, 0.05, 0.92, sprintf('R^2 = %.2f', r.r2), 'Units', 'normalized', 'FontSize', S.fs);
ax = nexttile(tl);
xq = 'Q_{eddy} (mSv)'; if wind, xq = 'Q_{eddy} + Q_{Ek} (mSv)'; end
ps_scatter(ax, T, Qf, Qm, S, c, xq, 'Model Q_{sb,off} (mSv)', ...
           sprintf('(c) Offshore Transport, c_e = %.2f', ce));
aq = [Qf; Qm]; aq = aq(isfinite(aq));
if ~isempty(aq) && min(aq) < 0
    lim = [min(aq) max(aq)] * 1.1; plot(ax, lim, lim, 'k--', 'LineWidth', 1.4); xlim(ax, lim); ylim(ax, lim);
    xline(ax, 0, 'Color', [0.5 0.5 0.5]); yline(ax, 0, 'Color', [0.5 0.5 0.5]);
end
text(ax, 0.05, 0.92, sprintf('R^2 = %.2f', r2_(Qm, Qf)), 'Units', 'normalized', 'FontSize', S.fs);
ps_save(fg, c, 'explore_zhao_fit', S);
end

% ═════════════════════════════════════════════════════════════════════════
function yh = form_(p, b, s, R)
% a (1 + c s)^n / (1 + b R) * base, bounded: 0 < b < 100, 0 < c < 100, |n| < 3
[a, bb, cc, nn] = coef_(p);
yh = a * b .* (1 + cc .* s) .^ nn ./ (1 + bb .* R);
end

function [a, b, c, n] = coef_(p)
a = exp(p(1)); b = 100 / (1 + exp(-p(2))); c = 100 / (1 + exp(-p(3))); n = 3 * tanh(p(4));
end

function yh = regime_(p, b, s, R, rg)
% no wind a b c n = p(1:4); upwelling a b = p(5:6), downwelling p(7:8), with the no-wind c, n
yh = form_(p(1:4), b, s, R);
up = rg > 0; dn = rg < 0;
q = [p(5:6), p(3:4)]; v = form_(q, b, s, R); yh(up) = v(up);
q = [p(7:8), p(3:4)]; v = form_(q, b, s, R); yh(dn) = v(dn);
end

function yh = fixed_(b, s, R, rg)
a = 0.086 * ones(size(s)); nn = ones(size(s)); cc = 8 * ones(size(s)); bb = zeros(size(s));
up = rg > 0; dn = rg < 0;
a(up) = 0.490; nn(up) = -1; cc(up) = 2;
a(dn) = 0.110; cc(dn) = 2; bb(dn) = 0.2;
yh = a .* b .* (1 + cc .* s) .^ nn ./ (1 + bb .* R);
end

function p = fit_(Mi, y, b, mask)
% least squares in log EKE over the runs in mask, from a few starting points
if Mi.np == 0, p = []; return; end
cost = @(p) cost_(Mi.pred(p, b), y, mask);
opt = optimset('Display', 'off', 'MaxIter', 4e4, 'MaxFunEvals', 8e4, 'TolX', 1e-9, 'TolFun', 1e-12);
best = Inf; p = Mi.p0;
for st = [0 -2 2]
    p0 = Mi.p0; p0(2:end) = p0(2:end) + st; p0(1) = Mi.p0(1);
    if numel(p0) >= 8, p0([5 7]) = Mi.p0([5 7]); end
    [q, J] = fminsearch(cost, p0, opt);
    if J < best, best = J; p = q; end
end
end

function J = cost_(yh, y, mask)
v = yh(mask);
if any(~isfinite(v) | v <= 0 | imag(v) ~= 0), J = 1e6; else, J = sum((log(v) - log(y(mask))) .^ 2); end
end

function ok = identifiable_(key, np, rg, mask)
% more runs than constants; the regime fit: 4 no-wind runs and 2 of each wind regime that has runs
ok = true;
if ~strcmp(key, 'regime'), ok = sum(mask) > np; return; end
ok = sum(mask & rg == 0) >= 4;
for g = [1 -1]
    if any(rg == g), ok = ok && sum(mask & rg == g) >= 2; end
end
end

function v = r2_(y, yh)
y = y(:); yh = yh(:); ok = isfinite(y) & isfinite(yh) & imag(yh) == 0;
if sum(ok) < 3, v = NaN; return; end
v = 1 - sum((y(ok) - yh(ok)) .^ 2) / sum((y(ok) - mean(y(ok))) .^ 2);
end

function t = num_(v)
if isfinite(v), t = sprintf('%.2f', v); else, t = '-'; end
end

function t = coef_str_(p)
[a, b, c, n] = coef_(p);
t = sprintf('a %.3g, b %.3g, c %.3g, n %.2f', a, b, c, n);
end

function t = regime_str_(p)
[a, b, c, n] = coef_(p(1:4)); [au, bu] = coef_([p(5:6), 0, 0]); [ad, bd] = coef_([p(7:8), 0, 0]);
t = sprintf('no wind a %.3g b %.3g c %.3g n %.2f; up a %.3g b %.3g; down a %.3g b %.3g', a, b, c, n, au, bu, ad, bd);
end
