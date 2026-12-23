function T = explore_eke_pathways(varargin)
% T = explore_eke_pathways(...)   two-pathway EKE budget: diagnostics of each closure
%
% Not a paper figure: a log and one 2 x 3 figure to decide the theory from.
% Everything is in the shelf box (x <= x_line, between the strips), depth
% integrated, area mean over the wet cells, per unit density, time mean over
% c.span; from the caches (ps_energy_maps, ps_fields), nothing new is read.
%
% THE BUDGET. Steady, the eddy energy is made by the two conversions and lost
% at a rate lambda:
%     EKE = (C_BC + C_BT) / lambda                    EKE m^3 s^-2, C m^3 s^-3
% lambda_diag = (C_BC + C_BT) / EKE per run, against
%     lambda_drag = 2 C_d u_b / H     bottom drag (= 2 f R, Zhao's R with u_b)
%     lambda_adv  = Vbar / L_box      eddies carried out of the box alongshore
%                                     (Vbar the box-mean alongshore speed)
%     lambda_th   = lambda_drag + lambda_adv
% THE SOURCES, each a reservoir times a rate, one constant each (the log
% mean of model / scaling over the runs where both are > 0):
%     C_BC = a_BC f MAPE              baroclinic: APE of the mean state (exact
%                                     local form, ps_energy_maps); f the Eady
%                                     rate of Zhao's wedge (M^2/N = f there)
%     C_BT = a_BT MKE S               barotropic: mean KE times the rms lateral
%                                     shear S of the depth-mean flow,
%                                     S^2 = <(dv/dx + du/dy)^2> over the box
% WIND, as a source of APE: upwelling Ekman transport lifts the front at a rate
%     P_w = tau g'_0 H0 / (2 rho0 f W)   (W = x_line; g'_0 from the initial
%                                         profile over the shelf depth H0)
%     the change of C_BC from the reference against P_w (wind runs only).
% TOGETHER: EKE_pred = (a_BC f MAPE + a_BT MKE S) / lambda_th, and the
% pathway fraction phi = C_BC / (C_BC + C_BT), model against closure.
%
% Writes plots/<cluster>/explore/explore_eke_pathways.png (log axes for the
% conversions: a run with one < 0 is not drawn, but it is in the log); the
% log has the table per run. Returns the table. Options: as ps_config.

c = ps_config(varargin{:}); S = ps_style();
f0 = c.f; rho0 = c.rho0;

% ── the runs, each once, with the first sweep it is in ─────────────────
labs = {}; grp = {};
for s = c.sweeps
    for L = s.labels
        if ~ismember(L{1}, labs), labs{end + 1} = L{1}; grp{end + 1} = s.key; end %#ok<AGROW>
    end
end
n = numel(labs);
nan_ = nan(n, 1);
[EKE, MKE, MAPE, EAPE, CBC, CBT, H, ub, Cd, Vb, Sh, tau, v0, gp0, H0, W, Lb] = deal(nan_);
ok = false(n, 1);
for k = 1:n
    try
        M = ps_energy_maps(c, labs{k}); F = ps_fields(c, labs{k});
    catch err
        fprintf('explore_eke_pathways: %s skipped (%s)\n', labs{k}, err.message); continue;
    end
    r = M.r; ok(k) = true;
    box = (M.x(:) <= r.x_line) & (M.y(:)' >= c.strip * 1e3 & M.y(:)' <= r.Ly - c.strip * 1e3);
    am = @(A) mean(A(box & isfinite(A)), 'omitnan');
    EKE(k) = am(M.EKE) / rho0; MKE(k) = am(M.MKE) / rho0; MAPE(k) = am(M.MAPE) / rho0;
    EAPE(k) = am(M.EAPE) / rho0; CBC(k) = am(M.CBC) / rho0; CBT(k) = am(M.CBT) / rho0;
    hb = M.h; hb(hb <= 0) = NaN; H(k) = am(hb);
    % the depth-mean flow (ps_fields' grid is the maps' grid: x <= Xmax, all y)
    hf = F.h; hf(hf <= 0) = NaN; vb = F.V ./ hf; ubr = F.U ./ hf;
    [~, dvdx] = gradient(vb, r.dy, r.dx);                           % rows x, columns y
    [dudy, ~] = gradient(ubr, r.dy, r.dx);
    s2 = (dvdx + dudy) .^ 2;
    bf = (F.x(:) <= r.x_line) & (F.y(:)' >= c.strip * 1e3 & F.y(:)' <= r.Ly - c.strip * 1e3);
    okf = bf & isfinite(s2); Sh(k) = sqrt(mean(s2(okf)));
    okv = bf & isfinite(F.V) & F.h > 0; Vb(k) = sum(F.V(okv)) / sum(F.h(okv));
    ub(k) = F.ub; Cd(k) = F.Cd;
    tau(k) = r.tau; v0(k) = r.v0; W(k) = r.x_line; Lb(k) = r.Ly - 2 * c.strip * 1e3;
    H0(k) = -r.Zsh;
    zt = max(M.z); gp0(k) = interp1(M.z, M.b0, zt) - interp1(M.z, M.b0, r.Zsh);
end
labs = labs(ok); grp = grp(ok); n = numel(labs);
pick = @(a) a(ok);
EKE = pick(EKE); MKE = pick(MKE); MAPE = pick(MAPE); EAPE = pick(EAPE); CBC = pick(CBC); CBT = pick(CBT);
H = pick(H); ub = pick(ub); Cd = pick(Cd); Vb = pick(Vb); Sh = pick(Sh); tau = pick(tau); v0 = pick(v0);
gp0 = pick(gp0); H0 = pick(H0); W = pick(W); Lb = pick(Lb);
if n == 0, error('explore_eke_pathways: no runs'); end

% ── budget and closures ─────────────────────────────────────────────────
lam_diag = (CBC + CBT) ./ EKE;
lam_drag = 2 * Cd .* ub ./ H;
lam_adv = abs(Vb) ./ Lb;
lam_th = lam_drag + lam_adv;
xbc = f0 * MAPE; xbt = MKE .* Sh;
a_bc = slope0_(xbc, CBC); a_bt = slope0_(xbt, CBT);
Cbc_p = a_bc * xbc; Cbt_p = a_bt * xbt;
EKE_p = (Cbc_p + Cbt_p) ./ lam_th;
EKE_b = (CBC + CBT) ./ lam_th;                      % the budget alone, with the diagnosed sources
phi = CBC ./ (CBC + CBT); phi_p = Cbc_p ./ (Cbc_p + Cbt_p);
Pw = tau .* gp0 .* H0 ./ (2 * rho0 * f0 .* W);
iref = find(strcmp(labs, c.ref), 1);
dCbc = CBC - CBC(iref); if isempty(iref), dCbc = nan(n, 1); end
iw = strcmp(grp(:), 'tau') | tau ~= 0;
gam = NaN; sel = iw & tau ~= 0 & isfinite(dCbc); if any(sel), gam = sum(Pw(sel) .* dCbc(sel)) / sum(Pw(sel) .^ 2); end   % signed: least squares through 0

T = table(labs', grp', false(n, 1), tau, v0, EKE, MKE, MAPE, EAPE, CBC, CBT, H, ub, Cd, Vb, Sh, gp0, ...
          lam_diag, lam_drag, lam_adv, Cbc_p, Cbt_p, EKE_p, EKE_b, phi, phi_p, Pw, dCbc, ...
    'VariableNames', {'run', 'sweep', 'cape_only', 'tau', 'v0', 'EKE', 'MKE', 'MAPE', 'EAPE', 'CBC', 'CBT', 'H', ...
    'ub', 'Cd', 'Vbar', 'S', 'gp0', 'lam_diag', 'lam_drag', 'lam_adv', 'CBC_pred', 'CBT_pred', 'EKE_pred', ...
    'EKE_budget', 'phi', 'phi_pred', 'Pw', 'dCBC'});
report_(T, a_bc, a_bt, gam, c);

% ── figure ──────────────────────────────────────────────────────────────
c.outdir = fullfile(c.outdir, 'explore'); if ~isfolder(c.outdir), mkdir(c.outdir); end
fg = figure('Color', 'w', 'Position', [40 40 1900 1250], 'Visible', 'off');
tl = tiledlayout(fg, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
d = 86400;
ps_scatter(nexttile(tl), T, d * lam_th, d * lam_diag, S, c, '\lambda_{drag} + \lambda_{adv} (day^{-1})', ...
           '(C_{BC} + C_{BT}) / EKE (day^{-1})', 'Loss Rate', 'log', true, 'legend', true);
ps_scatter(nexttile(tl), T, Cbc_p, CBC, S, c, sprintf('%.2g f MAPE (m^3 s^{-3})', a_bc), ...
           'C_{BC} (m^3 s^{-3})', 'Baroclinic Pathway', 'log', true);
ps_scatter(nexttile(tl), T, Cbt_p, CBT, S, c, sprintf('%.2g MKE S (m^3 s^{-3})', a_bt), ...
           'C_{BT} (m^3 s^{-3})', 'Barotropic Pathway', 'log', true);
ax = nexttile(tl);
ps_scatter(ax, T(iw, :), Pw(iw), dCbc(iw), S, c, 'P_w = \tau g''_0 H_0 / (2 \rho_0 f W) (m^3 s^{-3})', ...
           'C_{BC} - C_{BC,ref} (m^3 s^{-3})', 'Wind Input', 'oneone', false);
if isfinite(gam)
    xr = [min([Pw(iw); 0]) max([Pw(iw); 0])]; plot(ax, xr, gam * xr, 'k--', 'LineWidth', 1.4);
    text(ax, 0.05, 0.92, sprintf('\\gamma = %.2g', gam), 'Units', 'normalized', 'FontSize', S.fs);
end
yline(ax, 0, 'Color', [0.5 0.5 0.5]); xline(ax, 0, 'Color', [0.5 0.5 0.5]);
ps_scatter(nexttile(tl), T, EKE_p, EKE, S, c, 'EKE, two pathways (m^3 s^{-2})', 'EKE (m^3 s^{-2})', ...
           'EKE', 'log', true);
ax = nexttile(tl);
ps_scatter(ax, T, phi_p, phi, S, c, '\phi, closures', '\phi = C_{BC} / (C_{BC} + C_{BT})', 'Pathway Fraction');
xlim(ax, [0 1]); ylim(ax, [0 1]);
ps_save(fg, c, 'explore_eke_pathways', S);
end

% ═════════════════════════════════════════════════════════════════════════
function a = slope0_(x, y)
% one constant y = a x: the log mean of y / x over the runs where both are > 0
% (robust to one odd run; a run with a negative conversion is left out of the fit)
k = isfinite(x) & isfinite(y) & x > 0 & y > 0;
a = exp(mean(log(y(k) ./ x(k))));
if ~any(k), a = NaN; end
end

function e = rmsl_(p, m)
k = p > 0 & m > 0 & isfinite(p) & isfinite(m);
e = sqrt(mean((log10(p(k)) - log10(m(k))) .^ 2));
end

function report_(T, a_bc, a_bt, gam, c)
d = 86400;
fprintf('\nexplore_eke_pathways: %s, shelf box (x <= x_line, between the strips), per unit density\n', c.cluster);
fprintf('  %-34s %6s %9s %9s %9s %9s %9s %6s\n', 'run', 'tau', 'EKE', 'MKE', 'MAPE', 'C_BC', 'C_BT', 'phi');
for k = 1:height(T)
    fprintf('  %-34s %6.3f %9.2e %9.2e %9.2e %9.2e %9.2e %6.2f\n', T.run{k}, T.tau(k), T.EKE(k), T.MKE(k), ...
            T.MAPE(k), T.CBC(k), T.CBT(k), T.phi(k));
end
fprintf('  (EKE, MKE, MAPE m^3/s^2; C m^3/s^3; phi = C_BC / (C_BC + C_BT))\n');

fprintf('\n  LOSS RATE (day^-1): diagnosed (C_BC + C_BT) / EKE against drag 2 C_d u_b / H and alongshore flushing Vbar / L_box\n');
fprintf('  %-34s %8s %8s %8s %8s %7s %7s %7s %8s\n', 'run', 'diag', 'drag', 'adv', 'th', 'diag/th', 'u_b', 'H', 'S (1/s)');
for k = 1:height(T)
    fprintf('  %-34s %8.3f %8.3f %8.3f %8.3f %7.2f %7.3f %7.1f %8.2e\n', T.run{k}, d * T.lam_diag(k), d * T.lam_drag(k), ...
            d * T.lam_adv(k), d * (T.lam_drag(k) + T.lam_adv(k)), T.lam_diag(k) / (T.lam_drag(k) + T.lam_adv(k)), ...
            T.ub(k), T.H(k), T.S(k));
end

fprintf('\n  CLOSURES (one constant each, the log mean of model / scaling over the runs > 0; %d runs)\n', height(T));
fprintf('    C_BC = a_BC f MAPE   a_BC = %.3g   rms log10 error %.2f   (C_BC / f MAPE per run: %s)\n', a_bc, ...
        rmsl_(T.CBC_pred, T.CBC), sprintf('%.2g ', T.CBC ./ (c.f * T.MAPE)));
fprintf('    C_BT = a_BT MKE S    a_BT = %.3g   rms log10 error %.2f   (C_BT / MKE S per run: %s)\n', a_bt, ...
        rmsl_(T.CBT_pred, T.CBT), sprintf('%.2g ', T.CBT ./ (T.MKE .* T.S)));
if any(isfinite(T.EAPE))
    fprintf('    (C_BC / f EAPE per run, if EAPE is there: %s)\n', sprintf('%.2g ', T.CBC ./ (c.f * T.EAPE)));
end
fprintf('    wind: C_BC - C_BC,ref = gamma P_w   gamma = %.3g\n', gam);
fprintf('    %-34s %9s %9s %9s\n', 'run', 'P_w', 'dC_BC', 'ratio');
for k = find(T.tau ~= 0)'
    fprintf('    %-34s %9.2e %9.2e %9.2f\n', T.run{k}, T.Pw(k), T.dCBC(k), T.dCBC(k) / T.Pw(k));
end

fprintf('\n  EKE: budget with the diagnosed sources, (C_BC + C_BT) / lambda_th, rms log10 error %.2f\n', rmsl_(T.EKE_budget, T.EKE));
fprintf('       two-pathway closure, (a_BC f MAPE + a_BT MKE S) / lambda_th,   rms log10 error %.2f\n', rmsl_(T.EKE_pred, T.EKE));
fprintf('  %-34s %9s %9s %9s %6s %6s\n', 'run', 'EKE', 'budget', 'closure', 'phi', 'phi_p');
for k = 1:height(T)
    fprintf('  %-34s %9.2e %9.2e %9.2e %6.2f %6.2f\n', T.run{k}, T.EKE(k), T.EKE_budget(k), T.EKE_pred(k), T.phi(k), T.phi_pred(k));
end
end
