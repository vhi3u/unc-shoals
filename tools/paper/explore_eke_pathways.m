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
%     lambda_bot  = < 2 C_d s_b EKE_b > / EKE   quadratic drag on the eddies
%                   where they are: the bottom cell's EKE and rms speed
%                   (ps_fields eke_b, sb), box mean, over the depth-integrated
%                   EKE. diag / bot near 1: the loss is bottom drag.
%     lambda_flux = EKE carried out of the box by the mean flow, over the box's
%                   EKE: depth-mean velocity times depth-integrated EKE, through
%                   the downstream row (y = Ly - strip, out), the upstream row
%                   (y = strip, in) and the shelf break (x = x_line, offshore).
%                   (A depth-mean approximation of int v e dz; the pressure
%                   work <p'u'> is not in the output, so it is not counted.)
%     lambda_trend = d<EKE>/dt / <EKE> over the span (the windows' shelf means,
%                   ps_fields eke_win): energy going into growth, not lost
%     residual    = diag - bot - flux - trend: interior dissipation (biharmonic,
%                   vertical mixing), pressure work and the approximations
% THE SOURCES, each a reservoir times a rate, one constant each (the log
% mean of model / scaling over the runs where both are > 0):
%     C_BC = a_BC f MAPE              baroclinic: APE of the mean state (exact
%                                     local form, ps_energy_maps); f the Eady
%                                     rate of Zhao's wedge (M^2/N = f there)
%     C_BT = a_BT MKE S               barotropic: mean KE times the rms lateral
%                                     shear S of the depth-mean flow,
%                                     S^2 = <(dv/dx + du/dy)^2> over the box
% BAROCLINIC EFFICIENCY e = C_BC / (f MAPE), unforced runs, fitted as
%     a d^m   d = -Z_S / H0, the crest depth as a fraction of the shelf depth
%     a s^n   s = alpha N0 / f, alpha = (H0 + Z_S) / L_S (Zhao's slope Burger number)
%     a d^m s^n
% WIND, as a source of APE: upwelling Ekman transport lifts the front at a rate
%     P_w = tau g'_0 H0 / (2 rho0 f W)   (W = x_line; g'_0 from the initial
%                                         profile over the shelf depth H0)
%     the change of C_BC from the reference against P_w (wind runs only).
% TOGETHER: EKE_pred = (a_BC f MAPE + a_BT MKE S) / lambda_th, and the
% pathway fraction phi = C_BC / (C_BC + C_BT), model against closure.
%
% NORTH END (the wind runs' artifact at the north strip, y > Ly - strip):
%   box-top sensitivity  the shelf box's means and budget again with its top
%                        at y = 130, 120, 110, 100 km (export through that row)
%   full-width surface   time-mean surface fields over x 0 .. Lx (their own
%                        cache, c.cache/surface_<label>.mat; the paper caches
%                        stop at Xmax): y-profiles over the shelf and offshore
%                        (x >= x_line + 5 km, x_line = jet_xs the shelf break) of the surface EKE, the surface
%                        T anomaly (against the inflow row), the alongshore
%                        speed and the rms vorticity of the mean flow, |zeta|/f;
%                        means over y bands; the transport through the north
%                        boundary row, inflow (v < 0) and outflow, shelf and
%                        offshore (mSv)
%   second figure        explore_eke_pathways_y.png, those profiles against y
% WAKE LENGTH (log): the shelf-mean MAPE against y, its e-folding length downstream
%   of the shoal, and the length implied by the predicted MAPE's C, against the
%   frictional H / C_d, the arrested-wave f s L_S^2 / (C_d u_b) and the Taylor-cap
%   parameters; the bare shelf (paper_sweep_main run 16), when there, gives M0
%   and the baseline profile.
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
[EKE, MKE, MAPE, EAPE, CBC, CBT, H, ub, Cd, Vb, Sh, tau, v0, gp0, H0, W, Lb, Dbot, ekb, sbb, dcr, sB] = deal(nan_);
[Fout, Fin, Foff, Etot, trd] = deal(nan_);
[xxp, xxm, Qsp, Qsm, Qsb, QEk] = deal(nan_);
[Qbe, Qblk, Qupx, Qmo, Lsk, N0s, esf, Swk] = deal(nan_); [Qcum, xrw, Fbx, Ecum, Uz] = deal(cell(n, 1));
[Pyw, yw] = deal(cell(n, 1)); [y0s, sgs, sls, ytp] = deal(nan_);
ytops = [130 120 110 100]; BX = cell(n, 1); SF = cell(n, 1);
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
    % the shelf-mean MAPE at each y (x <= x_line, per rho0), for the wake length
    msh = M.MAPE(M.x(:) <= r.x_line, :) / rho0; msh(~isfinite(msh)) = NaN;
    Pyw{k} = mean(msh, 1, 'omitnan')'; yw{k} = M.y(:); y0s(k) = r.y0; sgs(k) = r.sigma; ytp(k) = r.Ly - c.strip * 1e3;
    hb = M.h; hb(hb <= 0) = NaN; H(k) = am(hb);
    % the depth-mean flow (ps_fields' grid is the maps' grid: x <= Xmax, all y)
    hf = F.h; hf(hf <= 0) = NaN; vb = F.V ./ hf; ubr = F.U ./ hf;
    [~, dvdx] = gradient(vb, r.dy, r.dx);                           % rows x, columns y
    [dudy, ~] = gradient(ubr, r.dy, r.dx);
    s2 = (dvdx + dudy) .^ 2;
    bf = (F.x(:) <= r.x_line) & (F.y(:)' >= c.strip * 1e3 & F.y(:)' <= r.Ly - c.strip * 1e3);
    okf = bf & isfinite(s2); Sh(k) = sqrt(mean(s2(okf)));
    % the same shear in the shoal's wake: x <= L_S + 5 km, y0 .. y0 + 30 km
    wk = (F.x(:) <= r.Ls_km * 1e3 + 5e3) & (F.y(:)' >= r.y0 & F.y(:)' <= r.y0 + 30e3) & isfinite(s2);
    Swk(k) = sqrt(mean(s2(wk)));
    okv = bf & isfinite(F.V) & F.h > 0; Vb(k) = sum(F.V(okv)) / sum(F.h(okv));
    ub(k) = F.ub; Cd(k) = F.Cd;
    okb = bf & isfinite(F.eke_b) & isfinite(F.sb);
    Dbot(k) = mean(2 * F.Cd * F.sb(okb) .* F.eke_b(okb));          % m^3/s^3 per unit area (per rho0)
    % EKE fluxes through the box's open sides (m^5/s^3), > 0 out of the box
    e2 = M.EKE / rho0; e2(~isfinite(e2)) = 0;                       % depth-integrated EKE, m^3/s^2
    ix = find(M.x(:) <= r.x_line); jy = find(M.y(:) >= c.strip * 1e3 & M.y(:) <= r.Ly - c.strip * 1e3);
    j1 = jy(1); j2 = jy(end); il = ix(end);
    vm = vb; vm(~isfinite(vm)) = 0; um = ubr; um(~isfinite(um)) = 0;
    Fout(k) = sum(vm(ix, j2) .* e2(ix, j2)) * r.dx;
    Fin(k) = sum(vm(ix, j1) .* e2(ix, j1)) * r.dx;
    Foff(k) = sum(um(il, jy) .* e2(il, jy)) * r.dy;
    wb = box & isfinite(M.EKE); Etot(k) = sum(e2(wb)) * r.dx * r.dy;
    % EKE trend over the span, from the windows' shelf means (1/s)
    tw = r.t(r.use) * 86400; ew = F.eke_win(:);
    if numel(ew) >= 2 && numel(tw) == numel(ew), pq = polyfit(tw(:), ew, 1); trd(k) = pq(1) / mean(ew); end
    % the same box, its top lowered
    for q = 1:numel(ytops), BX{k}(q) = box_terms_(M, F, r, c, ytops(q) * 1e3, vm, um, e2); end
    % full-width surface fields and the north boundary row
    try, SF{k} = surface_(c, r, labs{k}); catch err, fprintf('explore_eke_pathways: %s no surface fields (%s)\n', labs{k}, err.message); end
    ekb(k) = mean(F.eke_b(okb)); sbb(k) = mean(F.sb(okb));
    % steering (steering_test's rule on the cached depths): the ridge is a wall
    % inshore of the first x where 1 - h_ridge / H <= eps; Q_s,pred = Q_up(x_x)
    % half-width of the ridge: the cape's b, or 2 sigma with no cape (cape_length 0:
    % r.b = 0 and the flank would be empty)
    bw = r.b; if bw <= 0, bw = 2 * r.sigma; end
    jr = find(F.y >= r.y0 - bw & F.y <= r.y0 + bw); [~, jup] = min(abs(F.y - (c.strip + 1) * 1e3));
    Hx = F.h(:, jup); Hx(~isfinite(Hx)) = 0; hr = min(F.h(:, jr), [], 2); hr(~isfinite(hr)) = 0;
    % steering lift: int_0^x eta^2 H dx, eta = H - h_ridge (m^4), for the steering APE
    Ecum{k} = cumtrapz(F.x(:), max(Hx(:) - hr(:), 0) .^ 2 .* Hx(:)); N0s(k) = M.N0sq;
    iL = find(F.x(:) <= r.x_line & Hx(:) > 0);                    % shelf slope of the inflow row
    if numel(iL) >= 2, sls(k) = (Hx(iL(end)) - Hx(iL(1))) / (F.x(iL(end)) - F.x(iL(1))); end
    msf = bf & isfinite(F.eke_s) & isfinite(F.eke_bar); esf(k) = mean(F.eke_s(msf)) / mean(F.eke_bar(msf));
    ep = min(c.eps * r.v0 / 0.075, 0.99);
    ix_ = find((1 - hr ./ max(Hx, 1e-3)) <= ep & Hx > 0.5, 1);
    if isempty(ix_), xxp(k) = F.x(end); else, xxp(k) = F.x(ix_); end
    Qsp(k) = interp1(F.X, F.Qup, min(xxp(k), F.X(end)), 'linear', NaN);
    % measured flank transport over y0 - bw .. y0 (ps_fields' F.Qs uses r.b, 0 here)
    jf = find(F.y >= r.y0 - bw & F.y <= r.y0); iX = find(F.x <= F.X(end));
    Qo = sum(F.U(iX, jf), 2) * r.dy / 1e3; Qo(~isfinite(Qo)) = 0; [Qsm(k), im] = max(Qo); xxm(k) = F.x(iX(im));
    Qsb(k) = F.Qsb_off; QEk(k) = F.QEk;
    dcr(k) = -r.Zs / -r.Zsh;
    al = 0; if r.Ls_km > 0, al = (-r.Zsh + r.Zs) / (r.Ls_km * 1e3); end
    sB(k) = al * sqrt(M.N0sq) / f0;
    Lsk(k) = r.Ls_km; tau(k) = r.tau; v0(k) = r.v0; W(k) = r.x_line; Lb(k) = r.Ly - 2 * c.strip * 1e3;
    H0(k) = -r.Zsh;
    zt = max(M.z); gp0(k) = interp1(M.z, M.b0, zt) - interp1(M.z, M.b0, r.Zsh);
    % the shelf-break gate (eddy buoyancy flux) and the inflow row (steering)
    try
        Gt = gate_(c, r, labs{k}, M.alpha, M.beta);
        Qbe(k) = Gt.Fb / gp0(k) / 1e3; Qmo(k) = Gt.Qm_off;
        ixe = Gt.xr <= r.Ls_km * 1e3; zb = r.z(:)' < r.Zs;
        Qblk(k) = sum(Gt.vin(ixe, zb) .* r.dz(zb)', 'all') * r.dx / 1e3;
        Qupx(k) = sum(Gt.vin(ixe, :) .* r.dz(:)', 'all') * r.dx / 1e3;
        Qcum{k} = cumsum(sum(Gt.vin .* r.dz(:)', 2)) * r.dx / 1e3; xrw{k} = Gt.xr;   % Q_up(x), mSv
        Fbx{k} = Gt.Fb_x / gp0(k) / 1e3; Uz{k} = Gt.Uz;                                          % eddy flux at each x, mSv
    catch err
        fprintf('explore_eke_pathways: %s no gate fields (%s)\n', labs{k}, err.message);
    end
end
labs = labs(ok); grp = grp(ok); n = numel(labs); BX = BX(ok); SF = SF(ok);
pick = @(a) a(ok);
EKE = pick(EKE); MKE = pick(MKE); MAPE = pick(MAPE); EAPE = pick(EAPE); CBC = pick(CBC); CBT = pick(CBT);
H = pick(H); ub = pick(ub); Cd = pick(Cd); Vb = pick(Vb); Sh = pick(Sh); tau = pick(tau); v0 = pick(v0);
gp0 = pick(gp0); H0 = pick(H0); W = pick(W); Lb = pick(Lb);
Fout = pick(Fout); Fin = pick(Fin); Foff = pick(Foff); Etot = pick(Etot); trd = pick(trd);
Dbot = pick(Dbot); ekb = pick(ekb); sbb = pick(sbb); dcr = pick(dcr); sB = pick(sB);
Qbe = pick(Qbe); Qblk = pick(Qblk); Qupx = pick(Qupx); Qmo = pick(Qmo); Lsk = pick(Lsk); Swk = pick(Swk); N0s = pick(N0s); esf = pick(esf); Ecum = pick(Ecum); Uz = pick(Uz);
Qcum = pick(Qcum); xrw = pick(xrw); Fbx = pick(Fbx);
Pyw = pick(Pyw); yw = pick(yw); y0s = pick(y0s); sgs = pick(sgs); sls = pick(sls); ytp = pick(ytp);
xxp = pick(xxp); xxm = pick(xxm); Qsp = pick(Qsp); Qsm = pick(Qsm); Qsb = pick(Qsb); QEk = pick(QEk);
if n == 0, error('explore_eke_pathways: no runs'); end

% ── budget and closures ─────────────────────────────────────────────────
lam_diag = (CBC + CBT) ./ EKE;
lam_drag = 2 * Cd .* ub ./ H;
lam_adv = abs(Vb) ./ Lb;
lam_th = lam_drag + lam_adv;
lam_bot = Dbot ./ EKE;
lam_out = Fout ./ Etot; lam_in = Fin ./ Etot; lam_off = Foff ./ Etot;
lam_flux = lam_out - lam_in + lam_off;
lam_trd = trd; lam_trd(~isfinite(lam_trd)) = 0;
lam_meas = lam_bot + lam_flux + lam_trd;
lam_res = lam_diag - lam_meas;
EKE_m = (CBC + CBT) ./ lam_meas;                    % the budget with every measured loss
xbc = f0 * MAPE; xbt = MKE .* Sh;
a_bc = slope0_(xbc, CBC); a_bt = slope0_(xbt, CBT);
Cbc_p = a_bc * xbc; Cbt_p = a_bt * xbt;
EKE_p = (Cbc_p + Cbt_p) ./ lam_th;
EKE_b = (CBC + CBT) ./ lam_th;                      % the budget alone, with the diagnosed sources
EKE_bb = (CBC + CBT) ./ lam_bot;                    % the same with the bottom-cell drag
% baroclinic efficiency against the crest depth and s (unforced runs)
eff = CBC ./ (f0 * MAPE); un = tau == 0 & eff > 0;
fe = struct();
fe.d = plfit_(log(dcr), [], log(eff), un); fe.s = plfit_(log(sB), [], log(eff), un);
fe.ds = plfit_(log(dcr), log(sB), log(eff), un);
eff_d = exp(fe.d.p(1)) * dcr .^ fe.d.p(2);
Cbc_d = eff_d .* f0 .* MAPE;
EKE_d = (Cbc_d + CBT) ./ lam_bot;                   % C_BC from a d^m f MAPE, C_BT as diagnosed
phi = CBC ./ (CBC + CBT); phi_p = Cbc_p ./ (Cbc_p + Cbt_p);
Pw = tau .* gp0 .* H0 ./ (2 * rho0 * f0 .* W);
iref = find(strcmp(labs, c.ref), 1);
dCbc = CBC - CBC(iref); if isempty(iref), dCbc = nan(n, 1); end
iw = strcmp(grp(:), 'tau') | tau ~= 0;
gam = NaN; sel = iw & tau ~= 0 & isfinite(dCbc); if any(sel), gam = sum(Pw(sel) .* dCbc(sel)) / sum(Pw(sel) .^ 2); end   % signed: least squares through 0

T = table(labs', grp', false(n, 1), tau, v0, EKE, MKE, MAPE, EAPE, CBC, CBT, H, ub, Cd, Vb, Sh, gp0, ...
          lam_diag, lam_drag, lam_adv, Cbc_p, Cbt_p, EKE_p, EKE_b, phi, phi_p, Pw, dCbc, ...
    lam_bot, ekb, sbb, EKE_bb, dcr, sB, eff, eff_d, EKE_d, ...
    lam_out, lam_in, lam_off, lam_flux, lam_trd, lam_meas, lam_res, EKE_m, ...
    'VariableNames', {'run', 'sweep', 'cape_only', 'tau', 'v0', 'EKE', 'MKE', 'MAPE', 'EAPE', 'CBC', 'CBT', 'H', ...
    'ub', 'Cd', 'Vbar', 'S', 'gp0', 'lam_diag', 'lam_drag', 'lam_adv', 'CBC_pred', 'CBT_pred', 'EKE_pred', ...
    'EKE_budget', 'phi', 'phi_pred', 'Pw', 'dCBC', 'lam_bot', 'eke_bot', 'sb_box', 'EKE_budget_bot', ...
    'd', 's', 'eff', 'eff_d', 'EKE_d', ...
    'lam_out', 'lam_in', 'lam_off', 'lam_flux', 'lam_trend', 'lam_meas', 'lam_res', 'EKE_meas'});
T.Properties.UserData = struct('xl', W, 'ref', c.ref);
report_(T, a_bc, a_bt, gam, c);
report2_(T, fe);
report3_(T);
report4_(T, BX, ytops, c);
report5_(T, SF);

% ── THEORY AGAINST MODEL (Zhao et al. Fig. 11 analogue) ─────────────────
% EKE_th = (C_BC,th + C_BT,th) / lambda_th, every term a closure:
%   C_BC,th  = a d^m f MAPE + gamma_up max(P_w, 0) + gamma_dn min(P_w, 0)
%              (efficiency fit on the unforced runs; gammas: the wind runs'
%              residual against P_w, least squares through 0, each sign)
%   C_BT,th  = C_BC,th (1 - phi_bar) / phi_bar   (a fixed pathway fraction,
%              the median phi: no barotropic closure yet)
%   lambda_th = 2 C_d s_b eps_b / H        drag on the bottom eddies, eps_b the
%                                          median EKE_b H / EKE
%             + c_out |Vbar| / L_box       export by the mean flow
%             + lambda_int                 interior loss, median residual of the
%                                          unforced runs
% Three transports, each against its own closure:
%   EDDY FLUX across the shelf at every x (between the strips): the
%     model's eddy buoyancy flux as a volume flux, int int <u'b'> dz dy / g'_0,
%     <u'b'> = g (alpha (<uT> - <u><T>) - beta (<uS> - <u><S>)) over the span
%     (the time_avg uT, uS: within and between windows; c.cache/gate_<label>.mat),
%     at its largest magnitude over 2 km .. x_line (signed in the log; the gate
%     x_line itself, the jet axis, sees almost none), against Zhao Eq. 5, Q_eddy = 1.1 f L Ld_0 (EKE / H) / g'_0
%     (EKE_th and, in the log, the model EKE). What Zhao's Fig. 11b tests.
%   MEAN offshore transport Q_sb,off (time-mean u > 0 cells through x_line):
%     q v0 delta L_S (a standing meander: the shoal's cross-section times the
%     jet speed, q fitted through 0 on the unforced runs) + alpha Q_Ek,up
%     (alpha: the upwelling runs' remainder against Q_Ek); downwelling adds none
%   STEERED transport through the flank gate (y0 - 2 sigma .. y0; the shoal
%     ends inshore of x_line, so this water stays on the shelf):
%     Q_s = delta Q_up(min(L_c, L_S)), delta = 1 + Z_S / H0: the ridge blocks
%     the part of the column below its crest, of the inflow inshore of L_c
%     (one width, fitted: rms log error over all runs). In the log also
%     Q_up,blk (inflow inshore of L_S below the crest), delta Q_up(L_S) and
%     steering_test's crossing-point rule (eps = c.eps v0 / 0.075).
% WIND LOSS: lambda_int = lambda_0 + k u* / H, u* = sqrt(max(tau, 0) / rho0),
% k fitted (through 0) on the upwelling runs' residual over lambda_0.
% LOSS RESIDUAL lambda_res = lambda_diag - drag - export - trend per run, with
% its correlation against candidate variables, to choose its closure.
X = struct('Qbe', Qbe, 'Qblk', Qblk, 'Qupx', Qupx, 'Qmo', Qmo, 'v0', v0, 'dlt', 1 - dcr, 'd', dcr, 'Sh', Sh, ...
           'Vb', Vb, 'MKE', MKE, 'lam_bot', lam_bot, 'lam_flux', lam_flux, 'Ls', Lsk, 'rho0', rho0);
X.Qcum = Qcum; X.xr = xrw; X.Fbx = Fbx;
Th = theory_(T, H, Cd, sbb, ekb, Vb, Lb, lam_flux, lam_res, lam_diag, eff_d, f0, MAPE, CBC, CBT, Pw, tau, phi, ...
             gp0, H0, xxp, xxm, Qsp, Qsm, Qsb, QEk, fe.d.p, X);
for q = fieldnames(Th.col)', T.(q{1}) = Th.col.(q{1}); end
% ── items 1-4: predicted MAPE, barotropic closures, leave-one-out, scales ──
Dd = struct('run', {T.run}, 'tau', tau, 'v0', v0, 'H', H, 'Cd', Cd, 'sbb', sbb, 'ekb', ekb, 'Vb', Vb, 'Lb', Lb, ...
            'lam_flux', lam_flux, 'lam_res', lam_res, 'f0', f0, 'MAPE', MAPE, 'CBC', CBC, 'CBT', CBT, 'Pw', Pw, ...
            'phi', phi, 'gp0', gp0, 'H0', H0, 'Qsm', Qsm, 'Qsb', Qsb, 'QEk', QEk, 'Qe_mod', T.Qeddy_mod, 'EKE', EKE, ...
            'MKE', MKE, 'Sh', Sh, 'Swk', Swk, 'd', dcr, 'dlt', 1 - dcr, 'Ls', Lsk, 'W', W, 'N0s', N0s, 'esf', esf, 'rho0', rho0, 'ub', ub, 'sB', sB, 'sl', sls, ...
            'y0', y0s, 'sig', sgs, 'ytop', ytp, 'ybot', c.strip * 1e3);
r1 = ps_run(c, labs{1});
Dd.Qcum = Qcum; Dd.xr = xrw; Dd.Ecum = Ecum; Dd.Uz = Uz; Dd.z = r1.z; Dd.dz = r1.dz;
Dd.xedge = edges_(Dd);
framework2_(Dd);
framework3_(Dd);
Dd.Py = Pyw; Dd.yv = yw; Dd.nosh = [];
% the bare shelf (paper_sweep_main run 16, paper_unified run 14; excluded from the sweeps):
% its MAPE is M0 measured, its P(y) the wake's baseline
if ismember(c.cluster, {'paper_sweep_main', 'paper_unified'})
    try
        cn = c; cn.exclude = {};                                     % excluded from the sweeps only
        Mn = ps_energy_maps(cn, 'SH_ramp10_noshoal_dx250'); rn = Mn.r;
        bn = (Mn.x(:) <= rn.x_line) & (Mn.y(:)' >= c.strip * 1e3 & Mn.y(:)' <= rn.Ly - c.strip * 1e3) & isfinite(Mn.MAPE);
        mn = Mn.MAPE(Mn.x(:) <= rn.x_line, :) / rho0; mn(~isfinite(mn)) = NaN;
        Dd.nosh = struct('MAPE', mean(Mn.MAPE(bn)) / rho0, 'Py', mean(mn, 1, 'omitnan')', 'y', Mn.y(:));
    catch err
        fprintf('explore_eke_pathways: no bare-shelf run (%s)\n', err.message);
    end
end
wake_(Dd);
if ~isempty(Dd.nosh), baseline_(Dd); end

% ── figure ──────────────────────────────────────────────────────────────
c.outdir = fullfile(c.outdir, 'explore'); if ~isfolder(c.outdir), mkdir(c.outdir); end
fg = figure('Color', 'w', 'Position', [40 40 1900 1250], 'Visible', 'off');
tl = tiledlayout(fg, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
d = 86400;
ps_scatter(nexttile(tl), T, d * lam_meas, d * lam_diag, S, c, 'Drag + Export + Trend (day^{-1})', ...
           '(C_{BC} + C_{BT}) / EKE (day^{-1})', 'Loss Rate', 'log', true, 'legend', true);
ps_scatter(nexttile(tl), T, Cbc_p, CBC, S, c, sprintf('%.2g f MAPE (m^3 s^{-3})', a_bc), ...
           'C_{BC} (m^3 s^{-3})', 'Baroclinic Pathway', 'log', true);
ax = nexttile(tl);
ps_scatter(ax, T, dcr, 1e3 * eff, S, c, 'd = -Z_S / H_0', 'C_{BC} / (f MAPE) (\times10^{-3})', ...
           'Baroclinic Efficiency', 'oneone', false);
dd = linspace(min(dcr) * 0.9, max(dcr) * 1.1, 50);
plot(ax, dd, 1e3 * exp(fe.d.p(1)) * dd .^ fe.d.p(2), 'k--', 'LineWidth', 1.4);
text(ax, 0.05, 0.92, sprintf('%.2g d^{%.2f}', exp(fe.d.p(1)), fe.d.p(2)), 'Units', 'normalized', 'FontSize', S.fs);
ax = nexttile(tl);
ps_scatter(ax, T(iw, :), Pw(iw), dCbc(iw), S, c, 'P_w = \tau g''_0 H_0 / (2 \rho_0 f W) (m^3 s^{-3})', ...
           'C_{BC} - C_{BC,ref} (m^3 s^{-3})', 'Wind Input', 'oneone', false);
if isfinite(gam)
    xr = [min([Pw(iw); 0]) max([Pw(iw); 0])]; plot(ax, xr, gam * xr, 'k--', 'LineWidth', 1.4);
    text(ax, 0.05, 0.92, sprintf('\\gamma = %.2g', gam), 'Units', 'normalized', 'FontSize', S.fs);
end
yline(ax, 0, 'Color', [0.5 0.5 0.5]); xline(ax, 0, 'Color', [0.5 0.5 0.5]);
ps_scatter(nexttile(tl), T, EKE_d, EKE, S, c, '(a d^m f MAPE + C_{BT}) / \lambda_{bot} (m^3 s^{-2})', ...
           'EKE (m^3 s^{-2})', 'EKE', 'log', true);
ax = nexttile(tl);
ps_scatter(ax, T, phi_p, phi, S, c, '\phi, closures', '\phi = C_{BC} / (C_{BC} + C_{BT})', 'Pathway Fraction');
xlim(ax, [0 1]); ylim(ax, [0 1]);
ps_save(fg, c, 'explore_eke_pathways', S);
fig_y_(T, SF, c, S);
fig_th_(T, Th, c, S);
end

function Th = theory_(T, H, Cd, sbb, ekb, Vb, Lb, lam_flux, lam_res, lam_diag, eff_d, f0, MAPE, CBC, CBT, Pw, tau, phi, ...
                      gp0, H0, xxp, xxm, Qsp, Qsm, Qsb, QEk, pd, X)
d = 86400; un = tau == 0;
res = CBC - eff_d .* f0 .* MAPE;
lsq = @(m) ternary_(any(m), sum(Pw(m) .* res(m)) / sum(Pw(m) .^ 2), 0);
g_up = lsq(tau > 0 & isfinite(res)); g_dn = lsq(tau < 0 & isfinite(res));
Cbc = eff_d .* f0 .* MAPE + g_up * max(Pw, 0) + g_dn * min(Pw, 0);
pb = median(phi(phi > 0 & phi <= 1), 'omitnan');
Cbt = Cbc * (1 - pb) / pb;
eb = median(ekb .* H ./ T.EKE, 'omitnan');
l_bot = 2 * Cd .* sbb * eb ./ H;
c_out = slope0_(abs(Vb) ./ Lb, lam_flux); l_ex = c_out * abs(Vb) ./ Lb;
l_int = max(median(lam_res(un), 'omitnan'), 0);
us = sqrt(max(tau, 0) / X.rho0); zw = us ./ H; upw = tau > 0 & isfinite(lam_res);
k_w = 0; if any(upw), k_w = sum(zw(upw) .* (lam_res(upw) - l_int)) / sum(zw(upw) .^ 2); end
lam0 = l_bot + l_ex + l_int; E0 = (Cbc + Cbt) ./ lam0;     % without the wind loss
lam = lam0 + k_w * zw;
E = (Cbc + Cbt) ./ lam;
Ld0 = sqrt(gp0 .* H0) / f0; ce = 1.1;
Qe = ce * f0 * Lb .* Ld0 .* (E ./ H) ./ gp0 / 1e3;
Qe_m = ce * f0 * Lb .* Ld0 .* (T.EKE ./ H) ./ gp0 / 1e3;
% mean transport: q v0 delta L_S through 0 over the unforced runs, alpha Q_Ek,up over the upwelling remainder
xm = X.v0 .* X.dlt .* X.Ls; um_ = un & isfinite(Qsb) & isfinite(xm);
qm = sum(xm(um_) .* Qsb(um_)) / sum(xm(um_) .^ 2);
upq = tau > 0 & isfinite(Qsb); al_ek = NaN;
if any(upq), ex = Qsb(upq) - qm * xm(upq); al_ek = sum(QEk(upq) .* ex) / sum(QEk(upq) .^ 2); end
Qm_th = qm * xm + ternary_(isfinite(al_ek), al_ek, 0) * max(QEk, 0);
Qth = Qm_th;
% eddy flux: its largest magnitude across the shelf, 2 km .. x_line (signed:
% < 0 onshore, as where the light water is offshore); Eq. 5 is a magnitude
n = height(T); [Qpk, xpk] = deal(nan(n, 1));
for k = 1:n
    if isempty(X.Fbx{k}), continue; end
    sel = find(X.xr{k} >= 2e3 & X.xr{k} <= T.Properties.UserData.xl(k));
    [~, ii] = max(abs(X.Fbx{k}(sel))); Qpk(k) = X.Fbx{k}(sel(ii)); xpk(k) = X.xr{k}(sel(ii));
end
Qpa = abs(Qpk);
% steering: delta Q_up(min(L_c, L_S)), L_c fitted
Lcs = 2:0.5:60; errs = nan(size(Lcs));
for q = 1:numel(Lcs), errs(q) = rmsl_(steer_(X, Lcs(q)), Qsm); end
[~, iq] = min(errs); Lc = Lcs(iq); Qs_th = steer_(X, Lc);
m = sqrt(T.EKE ./ H);
Th.R2 = r2_(sqrt(E ./ H), m); Th.R2q = r2_(Qm_th, Qsb);
Th.R2e = r2_(Qe, Qpa); Th.R2s = r2_(Qs_th, Qsm);
Th.par = struct('g_up', g_up, 'g_dn', g_dn, 'phi_bar', pb, 'eps_b', eb, 'c_out', c_out, 'l_int', l_int);
Th.col = struct('eke_th', E, 'CBC_th', Cbc, 'CBT_th', Cbt, 'lam_th_all', lam, 'xx_pred', xxp, 'xx_meas', xxm, ...
                'Qs_pred', Qsp, 'Qs_meas', Qsm, 'Qsb_off', Qsb, 'QEk', QEk, 'Qeddy_th', Qe, 'Q_th', Qth, ...
                'Qeddy_mod', Qpa, 'Qeddy_signed', Qpk, 'x_eddy_pk', xpk, 'Qeddy_xline', X.Qbe, 'Qs_th', Qs_th, ...
                'Qup_blk', X.Qblk, 'Qup_Ls', X.Qupx);
% which piece costs the most: swap one diagnosed term back in at a time
Ed_src = (CBC + CBT) ./ lam;                   % diagnosed sources, theory losses
Ed_lam = (Cbc + Cbt) ./ lam_diag;              % theory sources, diagnosed loss rate
Ed_bt = (Cbc + CBT) ./ lam;                    % diagnosed C_BT only
fprintf('\n  THEORY AGAINST MODEL (Zhao Fig. 11 analogue)\n');
fprintf('  constants: a %.3g, m %.2f (efficiency); gamma_up %.3g, gamma_dn %.3g; phi_bar %.2f; eps_b %.3f; c_out %.2f; lambda_int %.3f day^-1\n', ...
    exp(pd(1)), pd(2), g_up, g_dn, pb, eb, c_out, d * l_int);
fprintf('  wind loss: lambda_int = %.3f + k u*/H day^-1, k = %.3g (u* = sqrt(tau+/rho0))\n', d * l_int, k_w);
fprintf('  sqrt(EKE / H): R^2 %.2f, rms log10 error %.2f (without the wind loss: R^2 %.2f, rms log10 %.2f)\n', ...
    Th.R2, rmsl_(E, T.EKE), r2_(sqrt(E0 ./ H), m), rmsl_(E0, T.EKE));
fprintf('    with the diagnosed C_BC + C_BT:  R^2 %.2f, rms log10 %.2f\n', r2_(sqrt(Ed_src ./ H), m), rmsl_(Ed_src, T.EKE));
fprintf('    with the diagnosed C_BT only:    R^2 %.2f, rms log10 %.2f\n', r2_(sqrt(Ed_bt ./ H), m), rmsl_(Ed_bt, T.EKE));
fprintf('    with the diagnosed loss rate:    R^2 %.2f, rms log10 %.2f\n', r2_(sqrt(Ed_lam ./ H), m), rmsl_(Ed_lam, T.EKE));
fprintf('\n  EDDY FLUX int int <u''b''> dz dy / g''_0 (mSv, > 0 offshore), its largest magnitude over 2 km .. x_line, against Zhao Eq. 5:\n');
fprintf('    with EKE_th: R^2 %.2f, rms log10 %.2f; with the model EKE: R^2 %.2f, rms log10 %.2f (magnitudes; %d of %d onshore)\n', Th.R2e, ...
    rmsl_(Qe, Qpa), r2_(Qe_m, Qpa), rmsl_(Qe_m, Qpa), nnz(Qpk < 0), nnz(isfinite(Qpk)));
cfit = exp(mean(log(Qpa(Qpa > 0) ./ Qe_m(Qpa > 0)), 'omitnan'));
fprintf('    c_e that would fit (log mean, model EKE): %.2f x 1.1 = %.2f\n', cfit, 1.1 * cfit);
xb = 0:5:60;
fprintf('    profile (mSv) at x = %s km; then x of the largest magnitude (km), its value, at x_line\n', sprintf('%g ', xb));
for k = 1:n
    if isempty(X.Fbx{k}), continue; end
    pv = interp1(X.xr{k} / 1e3, X.Fbx{k}, xb, 'nearest', NaN);
    fprintf('    %-34s%s | %5.1f %6.2f %6.2f\n', T.run{k}, sprintf(' %6.2f', pv), xpk(k) / 1e3, Qpk(k), X.Qbe(k));
end
fprintf('  MEAN Q_sb,off = q v0 delta L_S + alpha Q_Ek,up, q = %.3g mSv per (m/s km), alpha = %.2f: R^2 %.2f, rms log10 %.2f\n', ...
    qm, al_ek, Th.R2q, rmsl_(Qm_th, Qsb));
fprintf('    unforced, model / q v0 delta L_S:%s\n', sprintf(' %.2f', Qsb(un) ./ (qm * xm(un))));
fprintf('    wind runs, (Q_sb,off - q v0 delta L_S) / Q_Ek:%s\n', sprintf(' %+.2f', (Qsb(tau ~= 0) - qm * xm(tau ~= 0)) ./ QEk(tau ~= 0)));
fprintf('  STEERED Q_s = delta Q_up(min(L_c, L_S)), L_c = %.1f km fitted: R^2 %.2f, rms log10 %.2f\n', Lc, Th.R2s, rmsl_(Qs_th, Qsm));
fprintf('    Q_up,blk (inshore of L_S, below the crest): R^2 %.2f, rms log10 %.2f; delta Q_up(L_S): R^2 %.2f, rms log10 %.2f\n', ...
    r2_(X.Qblk, Qsm), rmsl_(X.Qblk, Qsm), r2_(X.dlt .* X.Qupx, Qsm), rmsl_(X.dlt .* X.Qupx, Qsm));
fprintf('    rms log10 error against L_c (km:error):%s\n', sprintf(' %g:%.2f', [Lcs(1:8:end); errs(1:8:end)]));
q0s = un & X.dlt > 0.79 & X.Ls >= 39 & Qsm > 0 & Qs_th > 0;
if nnz(q0s) >= 2
    p1 = polyfit(log(X.v0(q0s)), log(Qsm(q0s)), 1); p2 = polyfit(log(X.v0(q0s)), log(Qs_th(q0s)), 1);
    fprintf('    Q_s ~ v0^%.2f over the v0 runs; theory ~ v0^%.2f\n', p1(1), p2(1));
end
fprintf('    %-34s %6s %7s %7s %7s %7s %7s %6s %6s\n', 'run', 'delta', 'Q_s', 'Q_s,th', 'Qup_blk', 'dQup', 'Q_s/dl', 'xx_m', 'xx_p');
for k = 1:height(T)
    fprintf('    %-34s %6.2f %7.1f %7.1f %7.1f %7.1f %7.1f %6.1f %6.1f\n', T.run{k}, X.dlt(k), Qsm(k), Qs_th(k), X.Qblk(k), ...
        X.dlt(k) * X.Qupx(k), Qsm(k) / X.dlt(k), xxm(k) / 1e3, xxp(k) / 1e3);
end
% loss residual against candidates
lr = lam_res * d;
cand = {'tau+', max(tau, 0); 'tau-', -min(tau, 0); 'd', X.d; 'v0', X.v0; 'shear S', X.Sh; '|Vbar|', abs(X.Vb); ...
        'MKE/EKE', X.MKE ./ T.EKE; 'EKE/H', T.EKE ./ H; 'lambda_bot', d * X.lam_bot; 'lambda_flux', d * X.lam_flux};
fprintf('\n  LOSS RESIDUAL lambda_res (day^-1), unforced median %.3f:%s\n', median(lr(un), 'omitnan'), ...
    sprintf(' %.3f', lr));
fprintf('    correlation with:'); 
for q = 1:size(cand, 1)
    v = cand{q, 2}; okc = isfinite(v) & isfinite(lr);
    rr = corrcoef(v(okc), lr(okc)); fprintf('  %s %+.2f', cand{q, 1}, rr(1, 2));
end
fprintf('\n    the same over the unforced runs only:');
for q = [3 4 5 6 7 8 9 10]
    v = cand{q, 2}; okc = isfinite(v) & isfinite(lr) & un;
    rr = corrcoef(v(okc), lr(okc)); fprintf('  %s %+.2f', cand{q, 1}, rr(1, 2));
end
fprintf('\n');
fprintf('  %-34s %7s %8s %8s | %7s %7s %7s %7s | %7s %7s %6s %6s %6s %7s\n', 'run', 'tau', 'EKE', 'EKE_th', ...
    'bot', 'export', 'int', 'diag', 'Qsb_off', 'Q_th', 'Qs', 'Qs_prd', 'QEk', 'Qeddy');
for k = 1:height(T)
    fprintf('  %-34s %7.3f %8.2e %8.2e | %7.3f %7.3f %7.3f %7.3f | %7.1f %7.1f %6.1f %6.1f %6.1f %7.2f\n', T.run{k}, tau(k), ...
        T.EKE(k), E(k), d * l_bot(k), d * l_ex(k), d * l_int, d * lam_diag(k), Qsb(k), Qth(k), Qsm(k), Qsp(k), QEk(k), Qe(k));
end
fprintf('  (EKE m^3 s^-2, depth integrated; rates day^-1; Q mSv. x_x measured / predicted, km:%s)\n', ...
    sprintf(' %.1f/%.1f', [xxm(:)' / 1e3; xxp(:)' / 1e3]));
end

function fig_th_(T, Th, c, S)
fg = figure('Color', 'w', 'Position', [40 40 1500 1450], 'Visible', 'off');
tl = tiledlayout(fg, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);
ps_scatter(ax, T, sqrt(T.eke_th ./ T.H), sqrt(T.EKE ./ T.H), S, c, 'Theory \surdEKE (m s^{-1})', ...
           'Model \surdEKE (m s^{-1})', 'Eddy Kinetic Energy', 'legend', true);
lg = findobj(fg, 'Type', 'Legend'); if ~isempty(lg), set(lg, 'Location', 'southeast'); end
text(ax, 0.05, 0.92, sprintf('R^2 = %.2f', Th.R2), 'Units', 'normalized', 'FontSize', S.fs);
ax = nexttile(tl);
ps_scatter(ax, T, T.Qs_th, T.Qs_meas, S, c, '\delta Q_{up}(L_c) (mSv)', ...
           'Model Q_s (mSv)', 'Steered Transport');
text(ax, 0.05, 0.92, sprintf('R^2 = %.2f', Th.R2s), 'Units', 'normalized', 'FontSize', S.fs);
ax = nexttile(tl);
ps_scatter(ax, T, T.Qeddy_th, T.Qeddy_mod, S, c, 'Theory Q_{eddy} (mSv)', ...
           'Model |<u''b''>| / g''_0, Peak (mSv)', 'Eddy Flux');
text(ax, 0.05, 0.92, sprintf('R^2 = %.2f', Th.R2e), 'Units', 'normalized', 'FontSize', S.fs);
ae = [T.Qeddy_th; T.Qeddy_mod]; ae = ae(isfinite(ae));
if ~isempty(ae) && min(ae) < 0                     % an onshore eddy flux: show it
    lim = [min(ae) max(ae)] * 1.1; plot(ax, lim, lim, 'k--', 'LineWidth', 1.4); xlim(ax, lim); ylim(ax, lim);
    xline(ax, 0, 'Color', [0.5 0.5 0.5]); yline(ax, 0, 'Color', [0.5 0.5 0.5]);
end
ax = nexttile(tl);
ps_scatter(ax, T, T.Q_th, T.Qsb_off, S, c, 'q v_0 \delta L_S + \alpha Q_{Ek,up} (mSv)', ...
           'Model Q_{sb,off} (mSv)', 'Mean Offshore Transport');
text(ax, 0.05, 0.92, sprintf('R^2 = %.2f', Th.R2q), 'Units', 'normalized', 'FontSize', S.fs);
ps_save(fg, c, 'explore_eke_theory', S);
end

function G = gate_(c, r, label, al, be)
% time-mean fields at the shelf-break column x = x_line (all y, z) and the
% inflow row y = strip + 1 km (x <= Xmax, all z), from time_avg_3d over the
% span; cached in c.cache/gate_<label>.mat
cf = fullfile(c.cache, ['gate_' label '.mat']);
if ~c.refresh && isfile(cf)
    L = load(cf, 'G');
    if isfield(L.G, 'Fb_x') && L.G.stamp == r.stamp && isequal(L.G.span, c.span) && L.G.strip == c.strip && L.G.Xmax == c.Xmax
        G = L.G;
        if ~isfield(G, 'Uz'), G.Uz = uz_(r); save(cf, 'G'); end       % older cache: add the gate's u(z)
        return
    end
end
f = r.favg; ny = numel(r.y); nz = numel(r.z); nx = r.nx; ix = r.ixl; g = 9.80665;
info = ncinfo(f); have = {info.Variables.Name};
nu = 'u'; if any(strcmp(have, 'u_c')), nu = 'u_c'; end
nv = 'v'; if any(strcmp(have, 'v_c')), nv = 'v_c'; end
col = @(name, m) reshape(double(ncread(f, name, [ix 1 1 m], [1 ny nz 1])), ny, nz);
row = @(name, m) reshape(double(ncread(f, name, [1 r.jin 1 m], [nx 1 nz 1])), nx, nz);
nwin = numel(r.use);
[um, Tm, Sm, uTm, uSm] = deal(zeros(ny, nz)); [vin, Tin] = deal(zeros(nx, nz));
for m = r.use(:)'
    um = um + col(nu, m) / nwin; Tm = Tm + col('T', m) / nwin; Sm = Sm + col('S', m) / nwin;
    uTm = uTm + col('uT', m) / nwin; uSm = uSm + col('uS', m) / nwin;
    vin = vin + row(nv, m) / nwin; Tin = Tin + row('T', m) / nwin;
end
% the eddy buoyancy flux at every x <= Xmax: the full fields
full = @(name, m) double(ncread(f, name, [1 1 1 m], [nx ny nz 1]));
[u3, T3, S3, uT3, uS3] = deal(zeros(nx, ny, nz));
for m = r.use(:)'
    u3 = u3 + full(nu, m) / nwin; T3 = T3 + full('T', m) / nwin; S3 = S3 + full('S', m) / nwin;
    uT3 = uT3 + full('uT', m) / nwin; uS3 = uS3 + full('uS', m) / nwin;
end
fb3 = g * (al * (uT3 - u3 .* T3) - be * (uS3 - u3 .* S3)); fb3(T3 == 0) = 0;
dz3 = reshape(r.dz, 1, 1, []);
Fb_x = sum(sum(fb3(:, r.ja, :) .* dz3, 3), 2) * r.dy;                       % m^4/s^3 at each x
clear u3 T3 S3 uT3 uS3 fb3
wet = Tm ~= 0; dzr = r.dz(:)';
fb = g * (al * (uTm - um .* Tm) - be * (uSm - um .* Sm)); fb(~wet) = 0;     % <u'b'>, m^2/s^3
G = struct('stamp', r.stamp, 'span', c.span, 'strip', c.strip, 'Xmax', c.Xmax);
G.y = r.y; G.Fb_y = sum(fb .* dzr, 2); G.Fb_x = Fb_x;                                      % m^3/s^3 per unit y
G.Fb = sum(G.Fb_y(r.ja)) * r.dy;                                            % m^4/s^3
um(~wet) = 0; G.Qm_off = sum(max(um(r.ja, :), 0) .* dzr, 'all') * r.dy / 1e3;
G.Uz = sum(um(r.ja, :), 1) * r.dy;                                         % offshore transport per unit z (m^2/s)
vin(Tin == 0) = 0; G.vin = vin; G.xr = r.x(1:nx);
save(cf, 'G');
end

function Q = steer_(X, Lc)
% delta Q_up(min(L_c, L_S)) per run, mSv
n = numel(X.dlt); Q = nan(n, 1);
for k = 1:n
    if isempty(X.Qcum{k}), continue; end
    Q(k) = X.dlt(k) * interp1(X.xr{k}, X.Qcum{k}, min(Lc, X.Ls(k)) * 1e3, 'linear', NaN);
end
end

function Uz = uz_(r)
% time-mean u at the shelf-break column, summed over the box's y: m^2/s per unit z
f = r.favg; ny = numel(r.y); nz = numel(r.z);
info = ncinfo(f); have = {info.Variables.Name}; nu = 'u'; if any(strcmp(have, 'u_c')), nu = 'u_c'; end
um = zeros(ny, nz); Tm = zeros(ny, nz); nwin = numel(r.use);
for m = r.use(:)'
    um = um + reshape(double(ncread(f, nu, [r.ixl 1 1 m], [1 ny nz 1])), ny, nz) / nwin;
    Tm = Tm + reshape(double(ncread(f, 'T', [r.ixl 1 1 m], [1 ny nz 1])), ny, nz) / nwin;
end
um(Tm == 0) = 0; Uz = sum(um(r.ja, :), 1) * r.dy;
end

function P = closures_(D, tr, opt)
% every closure fitted on the runs tr, predicted for all runs.
% opt.mape: 'diag' (model MAPE), 'steer' (C 1/2 N0^2 int_0^L_S eta^2 H dx / W),
%           'flux' (C Q_s,th N0^2 (delta H0)^2 / (v0 W): the steered water lifted
%           by the shoal's height, over the time the mean flow keeps it in the box)
% opt.cbt:  'phi' (fixed pathway fraction), 'shear' (C_BT = c EKE S: eddies
%           drawing on the lateral shear at a rate S, moved into the loss rate),
%           'jet' (C_BT = c v0^3 delta H0 / L_S, parameters only)
n = numel(D.tau); un = D.tau == 0; f0 = D.f0; P = struct();
ws = warning('off', 'MATLAB:polyfit:PolyNotUnique'); warning('off', 'MATLAB:rankDeficientMatrix'); cw = onCleanup(@() warning(ws));
ok_ = @(m) m & tr(:);
% efficiency a d^m
eff = D.CBC ./ (f0 * D.MAPE); s1 = ok_(un & eff > 0 & D.d > 0);
pe = polyfit(log(D.d(s1)), log(eff(s1)), 1); effd = exp(pe(2)) * D.d .^ pe(1);
% steering width L_c: fitted, or each run's coastal-jet edge (opt.lc = 'edge')
if isfield(opt, 'lc') && strcmp(opt.lc, 'edge')
    P.Lc = NaN; P.Qs = nan(n, 1);
    for k = 1:n
        if ~isempty(D.Qcum{k}) && isfinite(D.xedge(k))
            P.Qs(k) = D.dlt(k) * interp1(D.xr{k}, D.Qcum{k}, min(D.xedge(k), D.Ls(k)) * 1e3, 'linear', NaN);
        end
    end
else
    Lcs = 2:0.5:60; er = nan(size(Lcs));
    for q = 1:numel(Lcs), Q = steer_(D, Lcs(q)); er(q) = rmsl_(Q(tr), D.Qsm(tr)); end
    [~, iq] = min(er); P.Lc = Lcs(iq); P.Qs = steer_(D, P.Lc);
end
% MAPE
switch opt.mape
    case 'diag', Mp = D.MAPE; P.Cm = NaN;
    case 'steer0'
        % M0 + C APE_steer (unforced runs, least squares), and the wind's APE as an
        % input rate times a residence time: + mu_up max(P_w, 0) + mu_dn min(P_w, 0)
        raw = nan(n, 1);
        for k = 1:n
            if ~isempty(D.Ecum{k}), raw(k) = 0.5 * D.N0s(k) * interp1(D.xr{k}, D.Ecum{k}, D.Ls(k) * 1e3) / D.W(k); end
        end
        sm = ok_(un & isfinite(raw) & D.MAPE > 0);
        cf = [ones(nnz(sm), 1), raw(sm)] \ D.MAPE(sm); P.M0 = cf(1); P.Cm = cf(2);
        M1 = P.M0 + P.Cm * raw; rw = D.MAPE - M1;
        lsm = @(m) ternary_(any(m), sum(D.Pw(m) .* rw(m)) / sum(D.Pw(m) .^ 2), 0);
        P.mu = [lsm(ok_(D.tau > 0 & isfinite(rw))), lsm(ok_(D.tau < 0 & isfinite(rw)))];
        Mp = max(M1 + P.mu(1) * max(D.Pw, 0) + P.mu(2) * min(D.Pw, 0), 0.05 * P.M0);
    otherwise
        if strcmp(opt.mape, 'steer')
            raw = nan(n, 1);
            for k = 1:n
                if ~isempty(D.Ecum{k}), raw(k) = 0.5 * D.N0s(k) * interp1(D.xr{k}, D.Ecum{k}, D.Ls(k) * 1e3) / D.W(k); end
            end
        else
            raw = P.Qs * 1e3 .* D.N0s .* (D.dlt .* D.H0) .^ 2 ./ (D.v0 .* D.W);
        end
        sm = ok_(un & raw > 0 & D.MAPE > 0);
        P.Cm = exp(mean(log(D.MAPE(sm) ./ raw(sm)))); Mp = P.Cm * raw;
end
P.MAPE = Mp;
res = D.CBC - effd .* f0 .* Mp;
lsq = @(m) ternary_(any(m), sum(D.Pw(m) .* res(m)) / sum(D.Pw(m) .^ 2), 0);
g_up = lsq(ok_(D.tau > 0 & isfinite(res))); g_dn = lsq(ok_(D.tau < 0 & isfinite(res)));
if isfield(opt, 'gam') && ~opt.gam, g_up = 0; g_dn = 0; end           % the wind only through MAPE
Cbc = effd .* f0 .* Mp + g_up * max(D.Pw, 0) + g_dn * min(D.Pw, 0);
% losses
eb = median(D.ekb(tr) .* D.H(tr) ./ D.EKE(tr), 'omitnan');
l_bot = 2 * D.Cd .* D.sbb * eb ./ D.H;
xo = abs(D.Vb) ./ D.Lb; c_out = slope0_(xo(tr), D.lam_flux(tr)); l_ex = c_out * xo;
l_int = max(median(D.lam_res(ok_(un)), 'omitnan'), 0);
zw = sqrt(max(D.tau, 0) / D.rho0) ./ D.H; upw = ok_(D.tau > 0 & isfinite(D.lam_res));
k_w = 0; if any(upw), k_w = sum(zw(upw) .* (D.lam_res(upw) - l_int)) / sum(zw(upw) .^ 2); end
lam = l_bot + l_ex + l_int + k_w * zw;
switch opt.cbt
    case 'phi'
        pb = median(D.phi(ok_(D.phi > 0 & D.phi <= 1)), 'omitnan'); E = Cbc / pb ./ lam; P.cbt = pb;
    case 'shear'
        sc = ok_(D.CBT > 0); cs = exp(mean(log(D.CBT(sc) ./ (D.EKE(sc) .* D.Sh(sc)))));
        g = lam - cs * D.Sh; E = Cbc ./ g; E(g <= 0) = NaN; P.cbt = cs;
    case 'shearwk'
        sc = ok_(D.CBT > 0); cs = exp(mean(log(D.CBT(sc) ./ (D.EKE(sc) .* D.Swk(sc)))));
        g = lam - cs * D.Swk; E = Cbc ./ g; E(g <= 0) = NaN; P.cbt = cs;
    case 'jet'
        xj = D.v0 .^ 3 .* D.dlt .* D.H0 ./ (D.Ls * 1e3); sc = ok_(D.CBT > 0);
        cj = exp(mean(log(D.CBT(sc) ./ xj(sc)))); E = (Cbc + cj * xj) ./ lam; P.cbt = cj;
end
P.E = E; P.lam = lam;
% transports
xm = D.v0 .* D.dlt .* D.Ls; um_ = ok_(un & isfinite(D.Qsb));
qm = sum(xm(um_) .* D.Qsb(um_)) / sum(xm(um_) .^ 2);
upq = ok_(D.tau > 0 & isfinite(D.Qsb)); al = 0;
if any(upq), ex = D.Qsb(upq) - qm * xm(upq); al = sum(D.QEk(upq) .* ex) / sum(D.QEk(upq) .^ 2); end
P.Qm = qm * xm + al * max(D.QEk, 0); P.qm = qm; P.al = al;
Ld0 = sqrt(D.gp0 .* D.H0) / f0;
P.Qe = 1.1 * f0 * D.Lb .* Ld0 .* (E ./ D.H) ./ D.gp0 / 1e3;
P.par = [exp(pe(2)), pe(1), g_up, g_dn, eb, c_out, l_int * 86400, k_w];
end

function xe = edges_(D)
% the coastal jet's offshore edge at the inflow row: the minimum of the
% depth-integrated inflow per unit width between the coastal maximum (x < 30 km)
% and the main jet's (x > 40 km)
n = numel(D.tau); xe = nan(n, 1);
for k = 1:n
    if isempty(D.Qcum{k}), continue; end
    x = D.xr{k}(:) / 1e3; q = gradient(D.Qcum{k}(:), x);
    i1 = find(x >= 1 & x <= 30); i2 = find(x >= 40);
    if isempty(i1) || isempty(i2), continue; end
    [~, a] = max(q(i1)); [~, b] = max(q(i2)); a = i1(a); b = i2(b);
    [~, c] = min(q(a:b)); xe(k) = x(a + c - 1);
end
end

function framework3_(D)
n = numel(D.tau); m = sqrt(D.EKE ./ D.H);
q2 = @(p, y) sprintf('R^2 %5.2f, rms log10 %4.2f', r2_(p, y), rmsl_(p, y));
    function [P, L] = both_(opt)
        P = closures_(D, true(n, 1), opt);
        L = struct('E', nan(n, 1), 'Qs', nan(n, 1), 'Qm', nan(n, 1), 'Qe', nan(n, 1), 'MAPE', nan(n, 1));
        for j = 1:n
            tr = true(n, 1); tr(j) = false;
            try
                Pj = closures_(D, tr, opt);
                L.E(j) = Pj.E(j); L.Qs(j) = Pj.Qs(j); L.Qm(j) = Pj.Qm(j); L.Qe(j) = Pj.Qe(j); L.MAPE(j) = Pj.MAPE(j);
            catch
            end
        end
    end
    function row_(name, P, L)
        fprintf('    %-30s EKE %s | loo %s\n', name, q2(sqrt(P.E ./ D.H), m), q2(sqrt(L.E ./ D.H), m));
    end
fprintf('\n  ════ FRAMEWORK, NEXT ROUND ════\n');
% ── 1. MAPE = M0 + C APE_steer + wind ──
fprintf('\n  1. MAPE = M0 + C APE_steer + mu_up max(P_w,0) + mu_dn min(P_w,0)\n');
[Pa, La] = both_(struct('mape', 'steer0', 'cbt', 'phi', 'gam', true));
[Pb, Lb] = both_(struct('mape', 'steer0', 'cbt', 'phi', 'gam', false));
fprintf('    M0 = %.3g m^3 s^-2, C = %.3g, mu_up = %.1f days, mu_dn = %.1f days (an APE residence time)\n', ...
    Pb.M0, Pb.Cm, Pb.mu(1) / 86400, Pb.mu(2) / 86400);
fprintf('    MAPE itself: %s | loo %s\n', q2(Pb.MAPE, D.MAPE), q2(Lb.MAPE, D.MAPE));
row_('wind in MAPE and gamma P_w', Pa, La);
row_('wind in MAPE only (gamma = 0)', Pb, Lb);
fprintf('    %-34s %9s %9s %7s\n', 'run', 'MAPE', 'theory', 'ratio');
for k = 1:n, fprintf('    %-34s %9.3f %9.3f %7.2f\n', D.run{k}, D.MAPE(k), Pb.MAPE(k), Pb.MAPE(k) / D.MAPE(k)); end
% ── 2. L_c from the coastal jet ──
fprintf('\n  2. STEERING with L_c = each run''s coastal-jet edge (no fitted constant)\n');
[Pe, Le] = both_(struct('mape', 'diag', 'cbt', 'phi', 'lc', 'edge'));
[Pf, Lf] = both_(struct('mape', 'diag', 'cbt', 'phi'));
fprintf('    edge:      %s | loo %s\n', q2(Pe.Qs, D.Qsm), q2(Le.Qs, D.Qsm));
fprintf('    fitted:    %s | loo %s (L_c = %.1f km)\n', q2(Pf.Qs, D.Qsm), q2(Lf.Qs, D.Qsm), Pf.Lc);
fprintf('    %-34s %6s %6s | %6s %6s %6s\n', 'run', 'edge', 'L_S', 'Q_s', 'edge', 'fit');
for k = 1:n, fprintf('    %-34s %6.1f %6.0f | %6.1f %6.1f %6.1f\n', D.run{k}, D.xedge(k), D.Ls(k), D.Qsm(k), Pe.Qs(k), Pf.Qs(k)); end
% ── 3. C_BT from the wake shear ──
fprintf('\n  3. BAROTROPIC: C_BT = c EKE S_wake (shear in x <= L_S + 5 km, y0 .. y0 + 30 km)\n');
sc = D.CBT > 0; rt = D.CBT(sc) ./ (D.EKE(sc) .* D.Swk(sc));
fprintf('    C_BT / (EKE S_wake): log-mean %.3g, rms log10 spread %.2f (box S: %.2f)\n', exp(mean(log(rt))), std(log10(rt), 1), ...
    std(log10(D.CBT(sc) ./ (D.EKE(sc) .* D.Sh(sc))), 1));
[Pw, Lw] = both_(struct('mape', 'diag', 'cbt', 'shearwk'));
row_('C_BT from the wake shear', Pw, Lw);
fprintf('    %-34s %9s %9s %9s\n', 'run', 'S_box', 'S_wake', 'C_BT/EKE S_wake');
for k = 1:n, fprintf('    %-34s %9.2e %9.2e %9.3g\n', D.run{k}, D.Sh(k), D.Swk(k), D.CBT(k) / (D.EKE(k) * D.Swk(k))); end
% ── together: the fully predictive set ──
fprintf('\n  TOGETHER: MAPE predicted (with gamma P_w kept in C_BC), C_BT from the wake shear, L_c fitted\n');
[Pt, Lt] = both_(struct('mape', 'steer0', 'cbt', 'shearwk', 'gam', true));
fprintf('    sqrt(EKE/H)      %s | loo %s\n', q2(sqrt(Pt.E ./ D.H), m), q2(sqrt(Lt.E ./ D.H), m));
fprintf('    steered Q_s      %s | loo %s\n', q2(Pt.Qs, D.Qsm), q2(Lt.Qs, D.Qsm));
fprintf('    mean Q_sb,off    %s | loo %s\n', q2(Pt.Qm, D.Qsb), q2(Lt.Qm, D.Qsb));
fprintf('    eddy flux        %s | loo %s\n', q2(Pt.Qe, D.Qe_mod), q2(Lt.Qe, D.Qe_mod));
fprintf('    %-34s %9s %9s %9s\n', 'run', 'EKE', 'theory', 'loo');
for k = 1:n, fprintf('    %-34s %9.2e %9.2e %9.2e\n', D.run{k}, D.EKE(k), Pt.E(k), Lt.E(k)); end
end

function wake_(D)
% WAKE LENGTH: over how far alongshore does the shoal's lifted water hold its
% APE? The predicted MAPE's C APE_steer is the full lift over L_w = C L_box.
% Measured: the shelf-mean MAPE P(y) downstream (+y) of its peak near the shoal,
% fitted as P_inf + A exp(-(y - y_pk) / l); the implied length per run,
% (MAPE - M0) L_box / APE_steer (M0, C from the unforced runs; wind runs carry
% their wind APE as well). Candidates, per run:
%   frictional (Signell & Geyer 1991)       l_f  = H / C_d,   l_fV = |Vbar| H / (C_d u_b)
%   arrested topographic wave (Csanady 1978) l_A  = f s L_S^2 / (C_d u_b)  (s the shelf slope;
%        on this coast, coast on the left of the flow, it spreads against the current)
%   Taylor cap (Huppert & Bryan 1976, Chapman & Haidvogel 1992): no length, its
%        parameters Bu = alpha N / f (the shoal's slope Burger number), Ro / delta,
%        Ro = v0 / (f L_S), delta = 1 - d the shoal's height over H0
n = numel(D.tau); f0 = D.f0; un = D.tau == 0;
P = closures_(D, true(n, 1), struct('mape', 'steer0', 'cbt', 'phi', 'gam', true));
fprintf('\n  ════ WAKE LENGTH ════\n');
fprintf('  fitted: M0 = %.3g m^3 s^-2, C = %.3g, L_w = C L_box = %.1f km\n', P.M0, P.Cm, P.Cm * median(D.Lb) / 1e3);
hasn = ~isempty(D.nosh);
if hasn
    fprintf('  bare shelf (run 16): M0 measured = %.3g m^3 s^-2 (fitted %.3g); below, P - P_bare(y) and L_imp use it\n', D.nosh.MAPE, P.M0);
    % C refitted with M0 fixed at the bare shelf's (unforced shoal runs)
    rw0 = nan(n, 1);
    for k = 1:n
        if ~isempty(D.Ecum{k}) && D.Ls(k) > 0, rw0(k) = 0.5 * D.N0s(k) * interp1(D.xr{k}, D.Ecum{k}, D.Ls(k) * 1e3) / D.W(k); end
    end
    q = un & isfinite(rw0) & isfinite(D.MAPE); C0 = sum(rw0(q) .* (D.MAPE(q) - D.nosh.MAPE)) / sum(rw0(q) .^ 2);
    fprintf('  C with M0 = the bare shelf''s: %.3g, L_w = %.1f km; MAPE %s\n', C0, C0 * median(D.Lb) / 1e3, ...
        sprintf('R^2 %.2f', r2_(D.nosh.MAPE + C0 * rw0(q), D.MAPE(q))));
    P.M0 = D.nosh.MAPE;
end
[lm, lq, Pin, Pup, ypk] = deal(nan(n, 1)); flat = false(n, 1); raw = nan(n, 1);
for k = 1:n
    y = D.yv{k}; Pk = D.Py{k};
    if ~isempty(D.Ecum{k}) && D.Ls(k) > 0
        raw(k) = 0.5 * D.N0s(k) * interp1(D.xr{k}, D.Ecum{k}, D.Ls(k) * 1e3) / D.W(k);
    end
    if isempty(y) || D.Ls(k) <= 0, continue; end
    up = y >= D.ybot & y <= D.y0(k) - 3 * D.sig(k) & isfinite(Pk); Pup(k) = mean(Pk(up));
    nr = find(y >= D.y0(k) - 2 * D.sig(k) & y <= D.y0(k) + 4 * D.sig(k) & isfinite(Pk));
    if isempty(nr), continue; end
    [~, im] = max(Pk(nr)); ypk(k) = y(nr(im));
    dn = find(y >= ypk(k) & y <= D.ytop(k) & isfinite(Pk)); if numel(dn) < 3, continue; end
    if hasn                                                          % the excess over the bare shelf
        Pb = interp1(D.nosh.y, D.nosh.Py, y(dn), 'linear', NaN); Pk = Pk(dn) - Pb(:); Pup(k) = 0;
    else
        Pk = Pk(dn);
    end
    [lm(k), Pin(k), flat(k)] = efold_(y(dn) - ypk(k), Pk);
    ex = Pk - Pup(k); if ex(1) > 0.1 * max(abs(Pk)), lq(k) = trapz(y(dn), ex) / ex(1); end
end
Li = (D.MAPE - P.M0) .* D.Lb ./ raw;                             % implied wake length, m
r = D.Cd .* D.ub;                                                % linear drag velocity, m/s
lf = D.H ./ D.Cd; lfv = abs(D.Vb) .* D.H ./ r; lA = f0 * D.sl .* (D.Ls * 1e3) .^ 2 ./ r;
Ro = D.v0 ./ (f0 * D.Ls * 1e3); dl = D.dlt;
fprintf('  %-34s %6s %6s %6s %6s | %6s %6s %6s | %5s %6s %6s %7s\n', 'run', 'y_pk', 'l_fit', 'l_eq', 'L_imp', ...
    'H/Cd', 'l_fV', 'l_A', 'Bu', 'Ro/dl', 'P_inf', 'P_up');
for k = 1:n
    fl = ''; if flat(k), fl = '*'; end
    fprintf('  %-34s %6.1f %5.1f%1s %6.1f %6.1f | %6.1f %6.1f %6.1f | %5.2f %6.2f %6.3f %7.3f\n', D.run{k}, ypk(k) / 1e3, ...
        lm(k) / 1e3, fl, lq(k) / 1e3, Li(k) / 1e3, lf(k) / 1e3, lfv(k) / 1e3, lA(k) / 1e3, D.sB(k), Ro(k) / dl(k), Pin(k), Pup(k));
end
fprintf('  (km; l_fit the e-folding length downstream of y_pk, * at the search''s upper bound: no decay in the box;\n');
fprintf('   l_eq = int (P - P_up) dy / (P_pk - P_up), P_up the mean over y_bot .. y0 - 3 sigma (with the bare shelf: P - P_bare, P_up = 0); P m^3 s^-2)\n');
fprintf('  alongshore profile P(y) (m^3 s^-2), every 10 km:\n  %-34s', 'y (km)');
yg = 20:10:130; fprintf(' %6.0f', yg); fprintf('\n');
for k = 1:n
    if isempty(D.yv{k}), continue; end
    fprintf('  %-34s', D.run{k}); fprintf(' %6.3f', interp1(D.yv{k} / 1e3, D.Py{k}, yg)); fprintf('\n');
end
if hasn, fprintf('  %-34s', 'bare shelf (run 16)'); fprintf(' %6.3f', interp1(D.nosh.y / 1e3, D.nosh.Py, yg)); fprintf('\n'); end
% each candidate against the measured lengths (unforced shoal runs)
s = un & D.Ls > 0 & isfinite(lm) & ~flat;
fprintf('  measured / candidate over the unforced runs (%d with a decay in the box): log-mean ratio, rms log10 spread, corr(log)\n', nnz(s));
C = {'H/C_d', lf; '|V| H/(C_d u_b)', lfv; 'f s L_S^2/(C_d u_b)', lA};
M = {'l_fit', lm; 'L_imp', Li};
for i = 1:size(M, 1)
    for j = 1:size(C, 1)
        q = s & M{i, 2} > 0 & C{j, 2} > 0; if nnz(q) < 2, continue; end
        lr = log10(M{i, 2}(q) ./ C{j, 2}(q)); cc = corrcoef(log(M{i, 2}(q)), log(C{j, 2}(q)));
        fprintf('    %-6s vs %-20s ratio %6.2f  spread %5.2f  corr %5.2f\n', M{i, 1}, C{j, 1}, 10 ^ mean(lr), std(lr, 1), cc(1, 2));
    end
end
% the sweep's own exponents: log l = c + a log L_S + b log delta + e log v0
for i = 1:size(M, 1)
    q = s & M{i, 2} > 0 & dl > 0;
    if nnz(q) >= 5
        X = [ones(nnz(q), 1), log(D.Ls(q)), log(dl(q)), log(D.v0(q))];
        ws = warning('off', 'MATLAB:rankDeficientMatrix'); b = X \ log(M{i, 2}(q)); warning(ws);
        fprintf('    %-6s ~ L_S^%.2f delta^%.2f v0^%.2f  (frictional: 0 0 0 (l_fV: v0^~0); arrested wave: L_S^2; Taylor cap: a delta dependence)\n', ...
            M{i, 1}, b(2), b(3), b(4));
    end
end
end

function baseline_(D)
% BACKGROUND APE: three tests of the MAPE predictor with the bare shelf (run 16).
%  (1) M0 = the bare shelf's box-mean MAPE, C the only fitted constant.
%  (2) A per-run background: the run's own P(y) upstream of the shoal (y_bot ..
%      y0 - 3 sigma), scaled to a box mean by the bare shelf's ratio (box mean /
%      upstream mean; its P(y) grows downstream): M0_k = g P_up,k. Measured, not
%      fitted. Over the wind runs, how much of the wind's APE it carries (mu refitted
%      on what is left).
%  (3) The shoal's height exponent: MAPE - M0 = C APE_steer delta^q, q fitted (APE_steer
%      goes as delta^2 through (H - h_S)^2: q = 0 keeps it, the excess then goes as
%      delta^(2+q)); and the implied wake length with it, (MAPE - M0) L_box / (APE_steer
%      delta^q): one L_w if its spread is small.
% Fits over the unforced shoal runs; leave-one-out (LOO) refits without the run.
n = numel(D.tau); un = D.tau == 0;
raw = nan(n, 1); Pup = nan(n, 1);
for k = 1:n
    if ~isempty(D.Ecum{k}) && D.Ls(k) > 0, raw(k) = 0.5 * D.N0s(k) * interp1(D.xr{k}, D.Ecum{k}, D.Ls(k) * 1e3) / D.W(k); end
    y = D.yv{k}; if isempty(y), continue; end
    u = y >= D.ybot & y <= D.y0(k) - 3 * D.sig(k) & isfinite(D.Py{k}); Pup(k) = mean(D.Py{k}(u));
end
yb = D.nosh.y; ub = yb >= D.ybot & yb <= median(D.y0 - 3 * D.sig) & isfinite(D.nosh.Py);
Pub = mean(D.nosh.Py(ub)); g = D.nosh.MAPE / Pub;
M0b = D.nosh.MAPE * ones(n, 1); M0k = g * Pup;
s = un & isfinite(raw) & isfinite(D.MAPE) & raw > 0;
fprintf('\n  ════ BACKGROUND APE (bare shelf, run 16) ════\n');
fprintf('  bare shelf: box mean %.4f, upstream (y %.0f-%.0f km) %.4f m^3 s^-2, ratio g = %.2f\n', D.nosh.MAPE, ...
    D.ybot / 1e3, median(D.y0 - 3 * D.sig) / 1e3, Pub, g);
fprintf('  per run: P_up, M0_k = g P_up, MAPE, MAPE - M0_bare, MAPE - M0_k, APE_steer, delta\n');
for k = 1:n
    fprintf('    %-34s %7.4f %7.4f %7.4f %8.4f %8.4f %8.4f %5.2f\n', D.run{k}, Pup(k), M0k(k), D.MAPE(k), ...
        D.MAPE(k) - M0b(k), D.MAPE(k) - M0k(k), raw(k), D.dlt(k));
end
% the fitted intercept, for reference
cf = [ones(nnz(s), 1), raw(s)] \ D.MAPE(s); pf = cf(1) + cf(2) * raw;
lo = nan(n, 1); is = find(s);
for i = is', q = s; q(i) = false; c2 = [ones(nnz(q), 1), raw(q)] \ D.MAPE(q); lo(i) = c2(1) + c2(2) * raw(i); end
fprintf('\n  MAPE over the %d unforced runs:            in sample R^2 (rms log10) | LOO R^2 (rms log10)\n', nnz(s));
fprintf('    fitted M0 %.4f + C APE_steer, C %.3g:     %5.2f (%4.2f) | %5.2f (%4.2f)\n', cf(1), cf(2), ...
    r2_(pf(s), D.MAPE(s)), rmsl_(pf(s), D.MAPE(s)), r2_(lo(s), D.MAPE(s)), rmsl_(lo(s), D.MAPE(s)));
B = {'(1) M0 bare', M0b; '(2) M0_k = g P_up', M0k};
qx = nan(2, 1);
for b = 1:2
    M0 = B{b, 2}; e = D.MAPE - M0;
    t = s & isfinite(M0);
    C = sum(raw(t) .* e(t)) / sum(raw(t) .^ 2); pr = M0 + C * raw;
    lo = nan(n, 1);
    for i = find(t)', q = t; q(i) = false; lo(i) = M0(i) + sum(raw(q) .* e(q)) / sum(raw(q) .^ 2) * raw(i); end
    fprintf('    %-18s + C APE_steer, C %.3g:     %5.2f (%4.2f) | %5.2f (%4.2f)   L_w = %.1f km\n', B{b, 1}, C, ...
        r2_(pr(t), D.MAPE(t)), rmsl_(pr(t), D.MAPE(t)), r2_(lo(t), D.MAPE(t)), rmsl_(lo(t), D.MAPE(t)), C * median(D.Lb) / 1e3);
    % (3) the height exponent: log(MAPE - M0) = log C + log APE_steer + q log delta
    t3 = t & e > 0 & D.dlt > 0;
    if nnz(t3) >= 3 && numel(unique(round(D.dlt(t3), 3))) >= 2
        X = [ones(nnz(t3), 1), log(D.dlt(t3))]; bq = X \ (log(e(t3)) - log(raw(t3)));
        qx(b) = bq(2); C3 = exp(bq(1)); pr3 = M0 + C3 * raw .* D.dlt .^ qx(b);
        lo3 = nan(n, 1);
        for i = find(t3)'
            q = t3; q(i) = false; X2 = [ones(nnz(q), 1), log(D.dlt(q))]; b2 = X2 \ (log(e(q)) - log(raw(q)));
            lo3(i) = M0(i) + exp(b2(1)) * raw(i) * D.dlt(i) ^ b2(2);
        end
        fprintf('    %-18s + C APE_steer delta^q, q %+.2f (excess ~ delta^%.2f), C %.3g: %5.2f (%4.2f) | %5.2f (%4.2f)\n', B{b, 1}, ...
            qx(b), 2 + qx(b), C3, r2_(pr3(t3), D.MAPE(t3)), rmsl_(pr3(t3), D.MAPE(t3)), r2_(lo3(t3), D.MAPE(t3)), rmsl_(lo3(t3), D.MAPE(t3)));
        Li = e .* D.Lb ./ raw; Lq = e .* D.Lb ./ (raw .* D.dlt .^ qx(b));
        fprintf('      implied L_w (km), APE_steer | with delta^q:%s\n', sprintf(' %s', strjoin(arrayfun(@(k) ...
            sprintf('%.0f|%.0f', Li(k) / 1e3, Lq(k) / 1e3), find(t3)', 'uni', 0), ' ')));
        fprintf('      spread (rms log10): %.2f | %.2f\n', std(log10(Li(t3)), 1), std(log10(Lq(t3)), 1));
    end
end
fprintf('      (runs:%s)\n', sprintf(' %s', strjoin(regexprep(D.run(s), '^SH_ramp10_|_sig5_dx250', ''), ', ')));
% the wind runs: how much of their APE the per-run background carries
w = D.tau ~= 0 & isfinite(raw) & isfinite(D.MAPE);
if any(w)
    fprintf('\n  wind runs: MAPE against the backgrounds (C from the unforced fit of each)\n');
    fprintf('    %-34s %7s %7s %7s %7s %7s %8s\n', 'run', 'tau', 'MAPE', 'M0b+CA', 'M0k+CA', 'P_up', 'P_w');
    Cb = sum(raw(s) .* (D.MAPE(s) - M0b(s))) / sum(raw(s) .^ 2); Ck = sum(raw(s) .* (D.MAPE(s) - M0k(s))) / sum(raw(s) .^ 2);
    for k = find(w)'
        fprintf('    %-34s %7.3f %7.4f %7.4f %7.4f %7.4f %8.2e\n', D.run{k}, D.tau(k), D.MAPE(k), M0b(k) + Cb * raw(k), ...
            M0k(k) + Ck * raw(k), Pup(k), D.Pw(k));
    end
    for b = 1:2
        M1 = B{b, 2} + ternary_(b == 1, Cb, Ck) * raw; rw = D.MAPE - M1;
        lsm = @(m) ternary_(any(m), sum(D.Pw(m) .* rw(m)) / sum(D.Pw(m) .^ 2), 0);
        mu = [lsm(w & D.tau > 0 & isfinite(rw)), lsm(w & D.tau < 0 & isfinite(rw))];
        Mp = M1 + mu(1) * max(D.Pw, 0) + mu(2) * min(D.Pw, 0); a = (s | w) & isfinite(Mp);
        fprintf('    %-18s: wind left over, mu_up %.1f d, mu_dn %.1f d; all runs with mu R^2 %.2f (rms log10 %.2f), without mu R^2 %.2f\n', ...
            B{b, 1}, mu(1) / 86400, mu(2) / 86400, r2_(Mp(a), D.MAPE(a)), rmsl_(Mp(a), D.MAPE(a)), r2_(M1(a), D.MAPE(a)));
    end
end
end

function [l, Pinf, flat] = efold_(y, P)
% P = Pinf + A exp(-y / l), l on a log grid 1 .. 500 km, least squares
ls = logspace(3, log10(500e3), 300); er = inf(size(ls)); cf = cell(size(ls));
for q = 1:numel(ls)
    X = [ones(numel(y), 1), exp(-y(:) / ls(q))]; cf{q} = X \ P(:); er(q) = sum((X * cf{q} - P(:)) .^ 2);
end
[~, iq] = min(er); l = ls(iq); Pinf = cf{iq}(1); flat = iq == numel(ls);
end

function framework2_(D)
n = numel(D.tau); un = D.tau == 0; d = 86400; m = sqrt(D.EKE ./ D.H);
q2 = @(p, y) sprintf('R^2 %5.2f, rms log10 %4.2f', r2_(p, y), rmsl_(p, y));
% one in-sample fit and one leave-one-out prediction per option
    function [P, L] = both_(opt)
        P = closures_(D, true(n, 1), opt);
        L = struct('E', nan(n, 1), 'Qs', nan(n, 1), 'Qm', nan(n, 1), 'Qe', nan(n, 1), 'MAPE', nan(n, 1));
        for j = 1:n
            tr = true(n, 1); tr(j) = false;
            try
                Pj = closures_(D, tr, opt);
                L.E(j) = Pj.E(j); L.Qs(j) = Pj.Qs(j); L.Qm(j) = Pj.Qm(j); L.Qe(j) = Pj.Qe(j); L.MAPE(j) = Pj.MAPE(j);
            catch
            end
        end
    end
fprintf('\n  ════ FRAMEWORK, ITEMS 1-4 ════\n');
% ── 3. leave-one-out, the current theory ──
[P0, L0] = both_(struct('mape', 'diag', 'cbt', 'phi'));
fprintf('\n  3. LEAVE-ONE-OUT: every constant refitted without the run it predicts (in-sample | left out)\n');
fprintf('    sqrt(EKE/H)      %s | %s\n', q2(sqrt(P0.E ./ D.H), m), q2(sqrt(L0.E ./ D.H), m));
fprintf('    steered Q_s      %s | %s\n', q2(P0.Qs, D.Qsm), q2(L0.Qs, D.Qsm));
fprintf('    mean Q_sb,off    %s | %s\n', q2(P0.Qm, D.Qsb), q2(L0.Qm, D.Qsb));
fprintf('    eddy flux        %s | %s\n', q2(P0.Qe, D.Qe_mod), q2(L0.Qe, D.Qe_mod));
fprintf('    %-34s %9s %9s %9s | %6s %6s %6s | %6s %6s %6s\n', 'run', 'EKE', 'in', 'loo', 'Qs', 'in', 'loo', 'Qsb', 'in', 'loo');
for k = 1:n
    fprintf('    %-34s %9.2e %9.2e %9.2e | %6.1f %6.1f %6.1f | %6.1f %6.1f %6.1f\n', D.run{k}, D.EKE(k), P0.E(k), L0.E(k), ...
        D.Qsm(k), P0.Qs(k), L0.Qs(k), D.Qsb(k), P0.Qm(k), L0.Qm(k));
end
fprintf('    constants (a m gamma_up gamma_dn eps_b c_out lambda_0 k), all runs: %s\n', sprintf('%.3g ', P0.par));
% ── 1. a predicted MAPE ──
fprintf('\n  1. PREDICTED MAPE (the APE of the mean state), one constant C fitted on the unforced runs\n');
[Ps, Ls] = both_(struct('mape', 'steer', 'cbt', 'phi'));
[Pf, Lf] = both_(struct('mape', 'flux', 'cbt', 'phi'));
fprintf('    steer: C 1/2 N0^2 int_0^L_S (H - h_ridge)^2 H dx / W        C = %.3g\n', Ps.Cm);
fprintf('    flux:  C Q_s,th N0^2 (delta H0)^2 / (v0 W)                 C = %.3g\n', Pf.Cm);
fprintf('    MAPE           steer: %s | loo %s\n', q2(Ps.MAPE, D.MAPE), q2(Ls.MAPE, D.MAPE));
fprintf('                   flux:  %s | loo %s\n', q2(Pf.MAPE, D.MAPE), q2(Lf.MAPE, D.MAPE));
fprintf('    sqrt(EKE/H), MAPE predicted   steer: %s | loo %s\n', q2(sqrt(Ps.E ./ D.H), m), q2(sqrt(Ls.E ./ D.H), m));
fprintf('                                  flux:  %s | loo %s\n', q2(sqrt(Pf.E ./ D.H), m), q2(sqrt(Lf.E ./ D.H), m));
ir = find(un & D.dlt > 0.79 & D.Ls >= 39 & abs(D.v0 - 0.1) < 1e-6, 1);
fprintf('    %-34s %9s %9s %9s %7s\n', 'run', 'MAPE', 'steer', 'flux', 'M/Mref');
for k = 1:n
    rr = NaN; if ~isempty(ir), rr = D.MAPE(k) / D.MAPE(ir); end
    fprintf('    %-34s %9.2e %9.2e %9.2e %7.2f\n', D.run{k}, D.MAPE(k), Ps.MAPE(k), Pf.MAPE(k), rr);
end
% ── 2. barotropic closures ──
fprintf('\n  2. BAROTROPIC PATHWAY: C_BT against candidate scalings (spread over the runs with C_BT > 0)\n');
sc = D.CBT > 0;
cand = {'MKE S', D.MKE .* D.Sh; 'EKE S', D.EKE .* D.Sh; 'v0^3 delta H0 / L_S', D.v0 .^ 3 .* D.dlt .* D.H0 ./ (D.Ls * 1e3); ...
        'C_BC (fixed share)', D.CBC};
for q = 1:size(cand, 1)
    rt = D.CBT(sc) ./ cand{q, 2}(sc); rt = rt(rt > 0 & isfinite(rt));
    fprintf('    C_BT / %-22s log-mean %9.3g, rms log10 spread %.2f\n', cand{q, 1}, exp(mean(log(rt))), std(log10(rt), 1));
end
fprintf('    C_BT < 0 in:%s\n', sprintf(' %s', D.run{~sc}));
[Ph, Lh] = both_(struct('mape', 'diag', 'cbt', 'shear')); [Pj, Lj] = both_(struct('mape', 'diag', 'cbt', 'jet'));
fprintf('    sqrt(EKE/H)  phi (now): %s | loo %s\n', q2(sqrt(P0.E ./ D.H), m), q2(sqrt(L0.E ./ D.H), m));
fprintf('                 shear:     %s | loo %s   (c = %.3g; EKE = C_BC / (lambda - c S))\n', ...
    q2(sqrt(Ph.E ./ D.H), m), q2(sqrt(Lh.E ./ D.H), m), Ph.cbt);
fprintf('                 jet:       %s | loo %s   (c = %.3g)\n', q2(sqrt(Pj.E ./ D.H), m), q2(sqrt(Lj.E ./ D.H), m), Pj.cbt);
fprintf('    %-34s %9s %9s %9s %9s %6s\n', 'run', 'C_BT', '/EKE S', '/MKE S', '/jet', 'phi');
for k = 1:n
    fprintf('    %-34s %9.2e %9.2e %9.2e %9.2e %6.2f\n', D.run{k}, D.CBT(k), D.CBT(k) / (D.EKE(k) * D.Sh(k)), ...
        D.CBT(k) / (D.MKE(k) * D.Sh(k)), D.CBT(k) / cand{3, 2}(k), D.phi(k));
end
% ── 4. the scales ──
fprintf('\n  4. SCALES\n');
fprintf('  (a) L_c: per run, the width L with delta Q_up(L) = Q_s, against the inflow''s cross-shelf structure\n');
fprintf('    %-34s %6s %6s %5s | %6s %7s %7s %7s\n', 'run', 'v0', 'tau', 'L_S', 'L_c*', 'x(qmax)', 'x(Q/2)', 'Qup(55)');
Lst = nan(n, 1);
for k = 1:n
    if isempty(D.Qcum{k}), continue; end
    x = D.xr{k} / 1e3; Qc = D.Qcum{k}; qx = gradient(Qc, x);
    tgt = D.Qsm(k) / D.dlt(k); i1 = find(Qc >= tgt, 1); if ~isempty(i1), Lst(k) = x(i1); end
    [~, imx] = max(qx); ih = find(Qc >= Qc(end) / 2, 1);
    fprintf('    %-34s %6.3f %6.3f %5.0f | %6.1f %7.1f %7.1f %7.1f\n', D.run{k}, D.v0(k), D.tau(k), D.Ls(k), Lst(k), x(imx), x(ih), Qc(end));
end
fprintf('    (x(qmax): where the depth-integrated inflow per unit width peaks; x(Q/2): half the inflow inshore of Xmax)\n');
us = sqrt(abs(D.tau) / D.rho0); dE = 0.4 * us / D.f0;
fprintf('  (b) Ekman share alpha: per wind run, (Q_sb,off - q v0 delta L_S) / Q_Ek, the Ekman depth 0.4 u*/f, and the\n');
fprintf('      time-mean offshore transport through the shelf break in the top 5 and 10 m and above the Ekman depth (mSv)\n');
fprintf('    %-34s %7s %7s %7s %7s | %7s %7s %7s %7s\n', 'run', 'tau', 'alpha', 'dE (m)', 'dE/H0', 'Q 5m', 'Q 10m', 'Q dE', 'Q_Ek');
for k = find(D.tau ~= 0)'
    a_k = (D.Qsb(k) - P0.qm * D.v0(k) * D.dlt(k) * D.Ls(k)) / D.QEk(k);
    qt = @(h) ternary_(isempty(D.Uz{k}), NaN, sum(D.Uz{k}(D.z(:)' > -h) .* D.dz(D.z(:)' > -h)') / 1e3);
    fprintf('    %-34s %7.3f %7.2f %7.1f %7.2f | %7.1f %7.1f %7.1f %7.1f\n', D.run{k}, D.tau(k), a_k, dE(k), dE(k) / D.H0(k), ...
        qt(5), qt(10), qt(dE(k)), D.QEk(k));
end
ex = D.lam_res - median(D.lam_res(un), 'omitnan');
fprintf('  (c) wind loss: the excess loss (lambda_res - lambda_0, day^-1) against candidate rates, and the surface\n');
fprintf('      share of the EKE (surface EKE / depth-mean EKE: > 1 surface-intensified)\n');
fprintf('    %-34s %7s %8s %8s %8s %7s\n', 'run', 'tau', 'excess', 'u*/H', 'tau', 'EKEs/EKE');
for k = 1:n
    fprintf('    %-34s %7.3f %8.3f %8.2e %8.3f %7.2f\n', D.run{k}, D.tau(k), d * ex(k), sqrt(max(D.tau(k), 0) / D.rho0) / D.H(k), D.tau(k), D.esf(k));
end
upw = D.tau > 0 & isfinite(ex); dnw = D.tau < 0 & isfinite(ex);
fm = {'u*/H', sqrt(abs(D.tau) / D.rho0) ./ D.H; '|tau|', abs(D.tau); 'u*^3 / EKE', (abs(D.tau) / D.rho0) .^ 1.5 ./ D.EKE};
for q = 1:size(fm, 1)
    xq = fm{q, 2}; kq = sum(xq(upw) .* ex(upw)) / sum(xq(upw) .^ 2);
    fprintf('    excess = k %-12s upwelling: k = %9.3g, rms %.3f day^-1; same k on downwelling: rms %.3f day^-1\n', fm{q, 1}, ...
        kq, d * sqrt(mean((ex(upw) - kq * xq(upw)) .^ 2)), d * sqrt(mean((ex(dnw) - kq * xq(dnw)) .^ 2)));
end
end

function v = r2_(p, m)
ok = isfinite(p) & isfinite(m); p = p(ok); m = m(ok);
v = 1 - sum((m - p) .^ 2) / sum((m - mean(m)) .^ 2);
end

% ═════════════════════════════════════════════════════════════════════════
function B = box_terms_(M, F, r, c, ytop, vm, um, e2)
% the shelf box x <= x_line (within Xmax), y = strip .. ytop: means and losses (1/s)
rho0 = c.rho0;
box = (M.x(:) <= r.x_line) & (M.y(:)' >= c.strip * 1e3 & M.y(:)' <= ytop);
am = @(A) mean(A(box & isfinite(A)), 'omitnan');
B.EKE = am(M.EKE) / rho0; B.CBC = am(M.CBC) / rho0; B.CBT = am(M.CBT) / rho0; B.MAPE = am(M.MAPE) / rho0;
okb = box & isfinite(F.eke_b) & isfinite(F.sb);
B.lam_bot = mean(2 * F.Cd * F.sb(okb) .* F.eke_b(okb)) / B.EKE;
ix = find(M.x(:) <= r.x_line); jy = find(M.y(:) >= c.strip * 1e3 & M.y(:) <= ytop);
j1 = jy(1); j2 = jy(end); il = ix(end);
Et = sum(e2(box & isfinite(M.EKE))) * r.dx * r.dy;
B.lam_out = sum(vm(ix, j2) .* e2(ix, j2)) * r.dx / Et;
B.lam_in = sum(vm(ix, j1) .* e2(ix, j1)) * r.dx / Et;
B.lam_off = sum(um(il, jy) .* e2(il, jy)) * r.dy / Et;
B.lam_diag = (B.CBC + B.CBT) / B.EKE;
B.lam_res = B.lam_diag - B.lam_bot - (B.lam_out - B.lam_in + B.lam_off);
B.phi = B.CBC / (B.CBC + B.CBT);
end

function G = surface_(c, r, label)
% time-mean surface fields over the full width, cached; the north boundary row's transport
cf = fullfile(c.cache, sprintf('surface_%s.mat', label));
if ~c.refresh && isfile(cf)
    L = load(cf, 'G');
    if L.G.stamp == r.stamp && isequal(L.G.span, c.span), G = L.G; return; end
end
fprintf('explore_eke_pathways: %s, full-width surface fields ... ', label); t0 = tic;
f = r.favg; info = ncinfo(f); have = {info.Variables.Name};
pk = @(a) a{find(ismember(a, have), 1)};
nu = pk({'u_c', 'u'}); nv = pk({'v_c', 'v'});
x = r.x(:); y = r.y(:); nx = numel(x); ny = numel(y); nz = numel(r.z);
[~, kt] = max(r.z);
rd2 = @(nm, m) double(ncread(f, nm, [1 1 kt m], [nx ny 1 1]));
A = struct('u', 0, 'v', 0, 'uu', 0, 'vv', 0, 'T', 0); nw = numel(r.use);
for m = r.use(:)'
    A.u = A.u + rd2(nu, m) / nw; A.v = A.v + rd2(nv, m) / nw;
    A.uu = A.uu + rd2('uu', m) / nw; A.vv = A.vv + rd2('vv', m) / nw; A.T = A.T + rd2('T', m) / nw;
end
wet = A.T ~= 0;
G.eke = 0.5 * max(A.uu - A.u .^ 2 + A.vv - A.v .^ 2, 0); G.eke(~wet) = NaN;
G.v = A.v; G.v(~wet) = NaN; G.T = A.T; G.T(~wet) = NaN;
[~, jin] = min(abs(y - (c.strip * 1e3 + 1e3)));
G.dT = G.T - G.T(:, jin);
uu = A.u; vv = A.v; uu(~wet) = NaN; vv(~wet) = NaN;
[~, dvdx] = gradient(vv, r.dy, r.dx); [dudy, ~] = gradient(uu, r.dy, r.dx);
G.zeta = (dvdx - dudy) / c.f;
% the north boundary row (the last row of centres) and the inflow row: depth-integrated v per column
Vn = 0; Vs = 0;
for m = r.use(:)'
    Vn = Vn + squeeze(double(ncread(f, nv, [1 ny 1 m], [nx 1 nz 1]))) / nw;
    Vs = Vs + squeeze(double(ncread(f, nv, [1 1 1 m], [nx 1 nz 1]))) / nw;
end
G.qn = sum(Vn .* r.dz(:)', 2) * r.dx; G.qs = sum(Vs .* r.dz(:)', 2) * r.dx;       % m^3/s per column
G.x = x; G.y = y; G.stamp = r.stamp; G.span = c.span;
G.xbrk = r.x_line;                                  % jet_xs: the shelf break
save(cf, 'G', '-v7.3');
fprintf('%.0f s\n', toc(t0));
end

function P = profiles_(G, r, c)
% y-profiles: shelf (x <= x_line) and offshore (x_break + 5 km .. Lx - 2 km)
sh = G.x <= r.x_line; of = G.x >= G.xbrk + 5e3 & G.x <= max(G.x) - 2e3;
P.y = G.y / 1e3;
P.eke_sh = mean(G.eke(sh, :), 1, 'omitnan'); P.eke_of = mean(G.eke(of, :), 1, 'omitnan');
P.dT_sh = mean(G.dT(sh, :), 1, 'omitnan'); P.dT_of = mean(G.dT(of, :), 1, 'omitnan');
P.v_of = mean(G.v(of, :), 1, 'omitnan'); P.v_sh = mean(G.v(sh, :), 1, 'omitnan');
P.zeta_of = sqrt(mean(G.zeta(of, :) .^ 2, 1, 'omitnan'));
P.qn_in = [sum(min(G.qn(sh), 0)), sum(min(G.qn(of), 0))] / 1e3;     % mSv, < 0 into the domain at the north
P.qn_out = [sum(max(G.qn(sh), 0)), sum(max(G.qn(of), 0))] / 1e3;
end

% ═════════════════════════════════════════════════════════════════════════
function a = slope0_(x, y)
% one constant y = a x: the log mean of y / x over the runs where both are > 0
% (robust to one odd run; a run with a negative conversion is left out of the fit)
k = isfinite(x) & isfinite(y) & x > 0 & y > 0;
a = exp(mean(log(y(k) ./ x(k))));
if ~any(k), a = NaN; end
end

function F = plfit_(x1, x2, y, k)
% log y = p1 + p2 x1 (+ p3 x2): least squares over k; rms log10 error
X = [ones(nnz(k), 1), x1(k)]; if ~isempty(x2), X = [X, x2(k)]; end
ok = all(isfinite(X), 2) & isfinite(y(k));
yy = y(k); X = X(ok, :); yy = yy(ok);
if size(X, 1) < size(X, 2) + 1, F.p = nan(1, size(X, 2)); F.e = NaN; F.n = size(X, 1); return; end
F.p = (X \ yy)'; F.e = sqrt(mean((X * F.p' - yy) .^ 2)) / log(10); F.n = size(X, 1);
end

function report2_(T, fe)
d = 86400;
fprintf('\n  BOTTOM DRAG ON THE EDDIES: lambda_bot = <2 C_d s_b EKE_b> / EKE (box means; day^-1)\n');
fprintf('  %-34s %8s %8s %8s %9s %9s %8s %8s\n', 'run', 'diag', 'bot', 'diag/bot', 'EKE_b', 'EKE/H', 'b/mean', 's_b box');
for k = 1:height(T)
    fprintf('  %-34s %8.3f %8.3f %8.2f %9.2e %9.2e %8.2f %8.3f\n', T.run{k}, d * T.lam_diag(k), d * T.lam_bot(k), ...
            T.lam_diag(k) / T.lam_bot(k), T.eke_bot(k), T.EKE(k) / T.H(k), T.eke_bot(k) / (T.EKE(k) / T.H(k)), T.sb_box(k));
end
fprintf('  (EKE_b the bottom cell''s, EKE/H the depth mean: b/mean < 1 = surface-intensified eddies; s_b box against u_b on the flank)\n');
fprintf('  budget (C_BC + C_BT) / lambda_bot: rms log10 error %.2f (with lambda_drag + lambda_adv: %.2f)\n', ...
        rmsl_(T.EKE_budget_bot, T.EKE), rmsl_(T.EKE_budget, T.EKE));

fprintf('\n  BAROCLINIC EFFICIENCY e = C_BC / (f MAPE), fitted over the unforced runs (rms log10 error, n runs)\n');
fprintf('    a d^m       a = %.3g  m = %+.2f            err %.2f  (n %d)\n', exp(fe.d.p(1)), fe.d.p(2), fe.d.e, fe.d.n);
fprintf('    a s^n       a = %.3g  n = %+.2f            err %.2f  (n %d)\n', exp(fe.s.p(1)), fe.s.p(2), fe.s.e, fe.s.n);
fprintf('    a d^m s^n   a = %.3g  m = %+.2f  n = %+.2f  err %.2f  (n %d)\n', exp(fe.ds.p(1)), fe.ds.p(2), fe.ds.p(3), fe.ds.e, fe.ds.n);
fprintf('  %-34s %6s %6s %9s %9s\n', 'run', 'd', 's', 'e', 'a d^m');
for k = 1:height(T)
    fprintf('  %-34s %6.2f %6.3f %9.2e %9.2e\n', T.run{k}, T.d(k), T.s(k), T.eff(k), T.eff_d(k));
end
fprintf('  EKE = (a d^m f MAPE + C_BT) / lambda_bot (C_BT as diagnosed): rms log10 error %.2f\n', rmsl_(T.EKE_d, T.EKE));
end

function report3_(T)
d = 86400;
fprintf('\n  EKE BUDGET OF THE BOX (day^-1, each over the box''s EKE; > 0 a loss)\n');
fprintf('  %-34s %7s | %7s %7s %7s %7s %7s %7s | %7s %7s %6s\n', 'run', 'diag', 'drag', 'out', '-in', 'offsh', 'trend', ...
        'sum', 'resid', 'flux/v0', 'v0');
for k = 1:height(T)
    fprintf('  %-34s %7.3f | %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f | %7.3f %7.2f %6.3f\n', T.run{k}, d * T.lam_diag(k), ...
            d * T.lam_bot(k), d * T.lam_out(k), -d * T.lam_in(k), d * T.lam_off(k), d * T.lam_trend(k), ...
            d * T.lam_meas(k), d * T.lam_res(k), d * T.lam_flux(k) / T.v0(k), T.v0(k));
end
fprintf('  (diag = (C_BC + C_BT) / EKE; out, in through the rows y = Ly - strip, strip; offsh through x = x_line;\n');
fprintf('   trend: growth over the span; resid = diag - sum: interior dissipation, pressure work, approximations;\n');
fprintf('   flux/v0 in day^-1 per m/s: constant = the export scales with the inflow)\n');
fprintf('  share of the diagnosed loss: drag %.0f%%, export %.0f%%, trend %.0f%%, residual %.0f%% (medians over the runs)\n', ...
        100 * median(T.lam_bot ./ T.lam_diag, 'omitnan'), 100 * median(T.lam_flux ./ T.lam_diag, 'omitnan'), ...
        100 * median(T.lam_trend ./ T.lam_diag, 'omitnan'), 100 * median(T.lam_res ./ T.lam_diag, 'omitnan'));
fprintf('  budget (C_BC + C_BT) / (drag + export + trend): rms log10 error %.2f\n', rmsl_(T.EKE_meas, T.EKE));
end

function report4_(T, BX, ytops, c)
d = 86400;
fprintf('\n  BOX-TOP SENSITIVITY: the shelf box (y = %g km .. top) with its top lowered; budget terms in day^-1\n', c.strip);
fprintf('  %-34s %5s %9s %9s %9s %6s %7s %7s %7s %7s %9s\n', 'run', 'top', 'EKE', 'C_BC', 'C_BT', 'phi', 'diag', 'drag', 'out', 'resid', 'e=CBC/fA');
for k = 1:height(T)
    for q = 1:numel(ytops)
        B = BX{k}(q);
        fprintf('  %-34s %5g %9.2e %9.2e %9.2e %6.2f %7.3f %7.3f %7.3f %7.3f %9.2e\n', ternary_(q == 1, T.run{k}, ''), ytops(q), ...
                B.EKE, B.CBC, B.CBT, B.phi, d * B.lam_diag, d * B.lam_bot, d * B.lam_out, d * B.lam_res, B.CBC / (c.f * B.MAPE));
    end
end
fprintf('  change from top %g to %g km (%%): \n', ytops(1), ytops(3));
fprintf('  %-34s %7s %7s %7s %7s %7s\n', 'run', 'EKE', 'C_BC', 'C_BT', 'out', 'resid');
for k = 1:height(T)
    a = BX{k}(1); b = BX{k}(3); pc = @(u, w) 100 * (w - u) / abs(u);
    fprintf('  %-34s %7.0f %7.0f %7.0f %7.0f %7.0f\n', T.run{k}, pc(a.EKE, b.EKE), pc(a.CBC, b.CBC), pc(a.CBT, b.CBT), ...
            pc(a.lam_out, b.lam_out), pc(a.lam_res, b.lam_res));
end
fprintf('  (a run whose numbers move a lot as the top comes down is affected near the north strip)\n');
end

function report5_(T, SF)
fprintf('\n  FULL-WIDTH SURFACE, means over y bands (km). Shelf: x <= x_line; offshore: x >= x_line + 5 km\n');
bands = [20 50; 50 90; 90 130; 130 150];
fprintf('  %-34s %-10s', 'run', 'field'); for b = 1:size(bands, 1), fprintf(' %8s', sprintf('%g-%g', bands(b, :))); end; fprintf('\n');
for k = 1:height(T)
    G = SF{k}; if isempty(G), continue; end
    P = profiles_(G, struct('x_line', T.Properties.UserData.xl(k)), []);
    rows = {'EKE_of', P.eke_of; 'EKE_sh', P.eke_sh; 'dT_of', P.dT_of; '|zeta|/f', P.zeta_of; 'v_of', P.v_of};
    for i = 1:size(rows, 1)
        fprintf('  %-34s %-10s', ternary_(i == 1, T.run{k}, ''), rows{i, 1});
        for b = 1:size(bands, 1)
            s = P.y >= bands(b, 1) & P.y < bands(b, 2); fprintf(' %8.2g', mean(rows{i, 2}(s), 'omitnan'));
        end
        fprintf('\n');
    end
    fprintf('  %-34s north row: shelf in %.1f out %.1f, offshore in %.1f out %.1f mSv\n', '', P.qn_in(1), P.qn_out(1), P.qn_in(2), P.qn_out(2));
end
fprintf('  (EKE m^2/s^2, surface; dT surface T minus the inflow row''s (K); |zeta|/f rms of the mean flow''s;\n');
fprintf('   v m/s; in < 0: water entering the domain through the north boundary)\n');
end

function fig_y_(T, SF, c, S)
% y-profiles of the surface diagnostics, every run; strips shaded
has = ~cellfun(@isempty, SF); if ~any(has), return; end
fg = figure('Color', 'w', 'Position', [40 40 1900 1150], 'Visible', 'off');
tl = tiledlayout(fg, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
fl = {'eke_sh', 'Shelf Surface EKE (m^2 s^{-2})'; 'eke_of', 'Offshore Surface EKE (m^2 s^{-2})'; ...
      'dT_sh', 'Shelf Surface \DeltaT (K)'; 'dT_of', 'Offshore Surface \DeltaT (K)'; ...
      'v_of', 'Offshore Surface v (m s^{-1})'; 'zeta_of', 'Offshore rms |\zeta|/f'};
tmax = max(abs(T.tau)); if tmax == 0, tmax = 1; end
cm = cmocean('balance', 256);
for i = 1:size(fl, 1)
    ax = nexttile(tl); hold(ax, 'on'); h = gobjects(0); nm = {};
    for k = find(has)'
        P = profiles_(SF{k}, struct('x_line', T.Properties.UserData.xl(k)), []);
        if T.tau(k) ~= 0
            col = cm(round(1 + 255 * (T.tau(k) / tmax + 1) / 2), :); lw = 2.4;
        elseif strcmp(T.run{k}, c.ref), col = [0 0 0]; lw = 3;
        else, col = [0.75 0.75 0.75]; lw = 1.2;
        end
        hh = plot(ax, P.y, P.(fl{i, 1}), '-', 'Color', col, 'LineWidth', lw);
        if T.tau(k) ~= 0, h(end + 1) = hh; nm{end + 1} = sprintf('\\tau = %+.2f', T.tau(k)); end %#ok<AGROW>
        if strcmp(T.run{k}, c.ref), h(end + 1) = hh; nm{end + 1} = 'Reference'; end %#ok<AGROW>
    end
    yl = ylim(ax); Ly = max(SF{find(has, 1)}.y) / 1e3;
    p1 = patch(ax, [0 c.strip c.strip 0], yl([1 1 2 2]), [0.92 0.92 0.92], 'EdgeColor', 'none');
    p2 = patch(ax, [Ly - c.strip Ly Ly Ly - c.strip], yl([1 1 2 2]), [0.92 0.92 0.92], 'EdgeColor', 'none');
    uistack([p1 p2], 'bottom');
    ylim(ax, yl); xlim(ax, [0 Ly]);
    ps_axes(ax, S, 'xlabel', 'y (km)', 'title', fl{i, 2});
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
    if i == 1, legend(ax, h, nm, 'Location', 'northwest', 'FontSize', S.fs_small); end
end
ps_save(fg, c, 'explore_eke_pathways_y', S);
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end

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
