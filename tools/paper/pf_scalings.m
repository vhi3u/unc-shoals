function pf_scalings(varargin)
% pf_scalings(...)   paper figures: the scalings that work, from the ps_theory table
%
% pf_scaling_transport (1 x 3):
%   (a) flank gate: model Q_s against the steering prediction Q_s,pred (no
%       Ekman term: Q_s is depth-integrated, the Ekman transport is not in it)
%   (b) the share of the steered water that leaves at the shelf break,
%       Q_sb,off / Q_s, against the gap from the obstacle's offshore end to the
%       shelf break in deformation radii, (x_break - x_tip) / Ld_0. Fit
%           Q_sb,off / Q_s = A exp(-k gap / Ld_0)
%       over the no-wind, no-slip runs (log-linear least squares). Wind and
%       free-slip runs are drawn but not fitted. Semi-log y, so the fit is a line.
%   (c) shelf break: model Q_sb,off against the chain Q_s,pred A exp(-k gap / Ld_0):
%       geometry, inflow and the initial stratification only (2 fitted constants)
% pf_scaling_energy (1 x 2):
%   (a) baroclinic C_BC against barotropic C_BT (mW/m^2, log-log, 1:1): which
%       conversion feeds the eddies, run by run
%   (b) EKE against a flushing balance: production P = C_BT + C_BC over the shelf,
%       eddies carried out of the box by the mean flow in L / v0, so
%           rho0 H0 EKE = C_fl P L / v0
%       L the box length between the strips, H0 the shelf depth; C_fl one
%       constant (log mean over every run with P > 0). Diagnostic: uses the
%       measured conversions. If it collapses, predicting EKE = predicting P.
% Same markers as pf_theory (ps_scatter). The log has the fits and the per-run
% tables. Options: as ps_config, and 'eps_v0', 'ce' (ps_theory), 'eke'
% ('shelf' or 'wake': the EKE in energy (b); 'wake' adds _wake to its name).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'eps_v0', true); addParameter(ip, 'ce', 1.1); addParameter(ip, 'eke', 'shelf');
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
T = ps_theory(c, 'eps_v0', o.eps_v0, 'ce', o.ce);
u = T.Properties.UserData; H0 = 26.3;
try, r0 = ps_run(c, c.ref); xbrk = r0.x_line / 1e3; catch, xbrk = 47.5; end   % no model output (theory.mat copied): the paper sweep's gate
fs = ~cellfun(@isempty, regexp(T.run, '(^|_)fs(_|$)', 'once'));

% ── transport ───────────────────────────────────────────────────────────
gap = xbrk - T.x_tip_km;                         % km
xg = gap * 1e3 ./ T.Ld0;                         % gap / Ld_0
fr = T.Q ./ T.Qs;
fit = T.tau == 0 & ~fs & isfinite(xg) & fr > 0 & isfinite(fr);
p = polyfit(xg(fit), log(fr(fit)), 1); k = -p(1); A = exp(p(2));
Qsb_pred = T.Qs_pred .* A .* exp(-k * xg);
fprintf('pf_scalings: shelf-break share Q_sb,off/Q_s = %.3g exp(-%.3g gap/Ld_0), fitted on %d runs (no wind, no slip);\n', A, k, nnz(fit));
fprintf('  e-folding gap %.2f Ld_0 = %.1f km (median Ld_0 %.1f km); x_break %.1f km\n', 1 / k, median(T.Ld0(fit)) / 1e3 / k, ...
        median(T.Ld0(fit)) / 1e3, xbrk);
fprintf('  rms log10 error: Q_s vs Q_s,pred %.2f (no wind %.2f); share vs fit %.2f; Q_sb,off vs chain %.2f (no wind %.2f)\n', ...
        rmsl_(T.Qs_pred, T.Qs), rmsl_(T.Qs_pred(T.tau == 0), T.Qs(T.tau == 0)), rmsl_(A * exp(-k * xg(fit)), fr(fit)), ...
        rmsl_(Qsb_pred, T.Q), rmsl_(Qsb_pred(T.tau == 0), T.Q(T.tau == 0)));
fprintf('\n  %-14s %6s %5s %6s %6s %6s %6s | %7s %7s | %7s %7s\n', 'run', 'tau', 'fit', 'gap', 'gap/Ld', 'off/s', 'fit', ...
        'Q_s', 'Qs_prd', 'Qsb_off', 'chain');
for j = 1:height(T)
    fprintf('  %-14s %6.3f %5d %6.1f %6.2f %6.2f %6.2f | %7.1f %7.1f | %7.1f %7.1f\n', T.run{j}, T.tau(j), fit(j), gap(j), xg(j), ...
            fr(j), A * exp(-k * xg(j)), T.Qs(j), T.Qs_pred(j), T.Q(j), Qsb_pred(j));
end

f = figure('Color', 'w', 'Position', [40 40 1850 600], 'Visible', 'off');
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ps_scatter(nexttile(tl), T, T.Qs_pred, T.Qs, S, c, 'Q_{s,pred} (mSv)', 'Q_s, model (mSv)', 'Flank gate', 'legend', true);
ax = nexttile(tl);
ps_scatter(ax, T, xg, fr, S, c, '(x_{break} - x_{tip}) / L_d', 'Q_{sb,off} / Q_s', 'Share leaving the shelf', 'oneone', false);
xs = linspace(0, max(xg(isfinite(xg))) * 1.1, 100);
plot(ax, xs, A * exp(-k * xs), 'k--', 'LineWidth', 1.4, 'HandleVisibility', 'off');
set(ax, 'YScale', 'log'); xlim(ax, [0 xs(end)]); axis(ax, 'square');
text(ax, 0.97, 0.95, sprintf('%.2f exp(-%.2f gap/L_d)', A, k), 'Units', 'normalized', 'HorizontalAlignment', 'right', ...
     'VerticalAlignment', 'top', 'FontSize', S.fs_text);
ps_scatter(nexttile(tl), T, Qsb_pred, T.Q, S, c, 'Q_{s,pred} A e^{-k gap/L_d} (mSv)', 'Q_{sb,off}, model (mSv)', 'Shelf break');
ps_save(f, c, 'pf_scaling_transport', S);

% ── energy ──────────────────────────────────────────────────────────────
if strcmp(o.eke, 'wake'), em = T.eke_wake; sfx = '_wake'; elab = 'wake box'; else, em = T.eke; sfx = ''; elab = 'shelf mean'; end
P = T.CBT + T.CBC;                               % W/m^2
g = P * u.Lbox ./ (c.rho0 * H0 * T.v0);          % m^2/s^2 before C_fl
ok = g > 0 & em > 0 & isfinite(g) & isfinite(em);
Cfl = exp(mean(log(em(ok) ./ g(ok))));
ef = Cfl * g; ef(~(g > 0)) = NaN;
sh = T.v0 .^ 2 .* T.delta; us = T.tau == 0 & em > 0;
Csh = exp(mean(log(em(us) ./ sh(us)), 'omitnan'));
fprintf('\npf_scalings: EKE (%s) flushing balance rho0 H0 EKE = C_fl (C_BT + C_BC) L / v0: C_fl = %.3g on %d runs\n', ...
        elab, Cfl, nnz(ok));
fprintf('  rms log10 error sqrt(EKE): flushing %.2f; shear C_sh v0^2 delta %.2f; a constant (the mean EKE) %.2f\n', ...
        rmsl_(sqrt(ef), sqrt(em)), rmsl_(sqrt(Csh * sh), sqrt(em)), ...
        rmsl_(sqrt(exp(mean(log(em(em > 0)))) * ones(size(em))), sqrt(em)));
fprintf('  (C_fl ~ 1: the eddies keep the energy made over the box until the flow carries them out)\n');
fprintf('\n  %-14s %6s %6s %8s %8s %8s %8s %6s\n', 'run', 'tau', 'v0', 'C_BT', 'C_BC', 'P', 'EKE', 'flush');
for j = 1:height(T)
    fprintf('  %-14s %6.3f %6.3f %8.4f %8.4f %8.4f %8.2f %8.2f\n', T.run{j}, T.tau(j), T.v0(j), 1e3 * T.CBT(j), ...
            1e3 * T.CBC(j), 1e3 * P(j), 1e4 * em(j), 1e4 * ef(j));
end
fprintf('  (conversions mW/m^2; EKE cm^2/s^2, model and flushing balance)\n');
nb = ~(T.CBT > 0 & T.CBC > 0);
if any(nb), fprintf('  not on the log-log C_BC/C_BT panel (a conversion <= 0): %s\n', strjoin(T.run(nb)', ', ')); end

f = figure('Color', 'w', 'Position', [40 40 1250 620], 'Visible', 'off');
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ps_scatter(nexttile(tl), T, 1e3 * T.CBT, 1e3 * T.CBC, S, c, 'C_{BT} (mW m^{-2})', 'C_{BC} (mW m^{-2})', ...
           'Eddy energy source', 'log', true, 'legend', true);
ps_scatter(nexttile(tl), T, 100 * sqrt(ef), 100 * sqrt(em), S, c, '\surd EKE, flushing (cm s^{-1})', ...
           '\surd EKE, model (cm s^{-1})', ['EKE, ' elab]);
ps_save(f, c, ['pf_scaling_energy' sfx], S);
end

% ═════════════════════════════════════════════════════════════════════════
function e = rmsl_(t, m)
t = t(:); m = m(:);
ok = isfinite(t) & isfinite(m) & t > 0 & m > 0;
e = sqrt(mean(log10(t(ok) ./ m(ok)) .^ 2));
end
