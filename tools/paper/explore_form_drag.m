function T = explore_form_drag(varargin)
% T = explore_form_drag(...)   the shoal's form drag, its momentum and energy budgets, and the
% flank vorticity terms: a test of diagnostics D1-D4 and D6 of the technical note
% "Form drag and vorticity on a coastal shoal" (vault Reports/form-drag-literature)
%
% Not a paper figure: a log and two 2 x 2 figures (plots/<cluster>/explore_form_drag.png and
% explore_form_drag_pmap.png, the pressure anomaly of D4P).
% Time means over c.span, as every ps_* cache. Per run, cached in c.cache/formdrag_<label>.mat.
%
% THE PRESSURE. The model does not save the free surface eta, so the time-mean
% surface pressure is rebuilt from the time-mean momentum balance of the top level,
%     dphi/dx =  f vbar - A_x,   dphi/dy = -f ubar - A_y,
%     A = d<uu>/dx + d<uv>/dy + d<uw>/dz  (and the same for v): the flux form of the
%     advection with the full second moments (mean flow and eddies), <uw> = 0 at the lid.
% Neglected: the parameterized vertical mixing of momentum (CATKE) and the horizontal
% (biharmonic) viscosity, the time trend, and the wind (no-wind runs only by default).
% phi is the least-squares fit of that gradient field (a Poisson problem) on the wet
% top cells between the strips, x <= Xmax; the misfit (the curl of the field, which no
% pressure can have) is logged as 'curl frac'. CHECK: the same rebuild from the level
% nearest z = -4 m, carried up hydrostatically, against the top level's: 'lvl diff'
% (rms difference over the rms of phi_s, common cells). Both small: the rebuild holds.
% Then, hydrostatic, per unit density, with b' = b - b0(z) (b0 the initial profile):
%     phi_s = phi_top + b'_top dz_top / 2      external part (= g eta + const)
%     phi(z) = phi_s - int_z^0 b' dz'          the internal part is the second term
% A function of z or of the local depth alone drops out of the drag below, so b0 and
% the constant in phi do not matter (the 'closure' check: zero for equal-depth ends).
%
% D1 FORM DRAG on the topography of the box y0 - Wy .. y0 + Wy (Wy 25 km), x <= x_line,
% summed over the staircase: every wet cell with solid to its north pushes the solid
% +y by phi dz dx, with solid to its south -y. F (m^4/s^2, per rho0) > 0: a drag on the
% northward current. F_ext and F_int: the same with phi_s alone and with -int b' alone
% (Warner and MacCready 2014's external and internal drag). Also as transports:
%     Q_F = F / (f L_S)  and  F / (f x_line)   (mSv)  against Q_s and Q_sb,off.
% D2 HYBRID LAW (Klymak et al. 2021) on the shoal's footprint:
%     F_K = (pi/2) L_S (N h^2 u0 + pi h u0^2),  h = H0 - |Z_S|, u0 = v0
% N: bulk N of the layer below the crest upstream of the shoal (x <= L_S,
% y0 - Wy .. y0 - 3 sigma); also the whole column's. Nh/v0 and hhat = N h/(f sigma).
% Constant k = <F / F_K> (log mean) and the exponents in v0 and h, model and law.
% D3 ENERGY: P = F v0 per unit box area (box x <= x_line between the strips, as
% explore_eke_pathways) against C_BC + C_BT (ps_energy_maps): eta = (C_BC + C_BT) / P.
% P_int, P_ext against MAPE - M0 (M0 the bare shelf's) and C_BT. Wake (x <= L_S + 5 km,
% y0 + 3 sigma .. y0 + 30 km) EKE / MKE.
% D4 MOMENTUM BUDGET of the same box, full depth, steady, alongshore (y), per rho0:
%     MF_y + MF_x + Cor + PE + F - Bs = residual
%     MF_y  <vv> through the north end minus the south end; MF_x <uv> through x_line
%     Cor   f int ubar dV;   PE  int phi dz dx at the north end minus the south end
%     Bs    the bottom drag on the fluid, -C_d s_b vbar_b, over the box's bottom cells
% (MF, PE at the end rows' cell centres). If Cor carries F, the drag sets a net
% cross-shelf transport, Q_Cor = Cor / (f x_line), the mean over x of int u dy dz.
% D4X THE SAME BUDGET ACROSS EACH LINE x = X: the X-derivative of the budget of the box
% 0..X (y0 - Wy .. y0 + Wy), per unit X (m^3/s^2), with T(X) = int int u dy dz the net
% cross-shore transport through the line:
%     f T + dPE/dX + dF/dX - dB/dX + dMF_y/dX + d<uv flux>/dX = residual
% dF/dX is the form drag on the shoal's column at X, zero past the shoal's tip, so at
% the shelf break T is set by the local end-pressure difference, bottom drag and
% momentum flux; F can act there only through them. Logged as transports (mSv):
% T = T_PE + T_F + T_B + T_MF + T_res (each term / f), at X = L_S / 2, L_S, midway
% to x_line and x_line (means over +- 1.5 km), against Q_sb,net and Q_sb,off.
% D4P THE SHOAL'S PRESSURE ANOMALY: each shoal run's rebuilt pressure minus the bare
% shelf's scaled by v0 / v0_bare (Pa), each relative to its box mean, at the surface and at the level nearest
% z = -20 m (below every crest). Its peak-to-peak amplitude along y over the box rows at
% X = L_S / 2, L_S and x_line; its e-folding offshore past the tip (L_S + 2 km to
% x_line + 30 km) against R_d = N H0 / f and sigma; and the anomaly's end-pressure
% transport dT_PE(X) = -(pe - pe0) / f. Figure: the reference's two maps, dT_PE(X) for
% every shoal run, and the surface anomaly along x = x_line.
% D6 VORTICITY on the flanks (Jagannathan et al. 2021), depth-integrated, from
% fields smoothed over 1 km (the staircase): BPT = J(phi_b, h), BSC = curl(D),
% BSDT = (D_x h_y - D_y h_x) / dz_b, D = -C_d s_b u_b the bottom drag (m^2/s^2) acting in
% the bottom cell of thickness dz_b (h the depth > 0; each term > 0 a cyclonic source),
% integrated over the upstream flank (x <= L_S, y0 - 3 sigma .. y0), the downstream
% flank (y0 .. y0 + 3 sigma) and the wake; flow turning = BPT - BSDT. Also the wake's
% mean circulation, int zeta dA of the depth-mean flow.
%
% D7 REGIME NUMBERS (separation and Burger tests from the shoal literature), from the
% analytic bottom (ps_bottom, capeprofile_bottom; not the staircase) and ps_fields:
%     r_root, r_tip  the least radius of curvature of the isobath midway between the crest
%                    and the shelf, where it turns from the coast onto the shoal's upstream
%                    flank (root, y <= y0) and around the shoal's tip (km)
%     u_c, W         the upstream current (rows y0 - 5 sigma .. y0 - 3 sigma): core speed
%                    max V/h and width int V dx / max V, x <= x_line
%     Ro_c = u_c / (f r)   separation at a bend for Ro_c > ~1 (plumes at capes)
%     W / r                crossing a bend for W / r > 1 (Sutherland and Cenedese 2009)
%     Ro_s = u_c / (f sigma), Bu = N H0 / (f sigma)   (Castelao and Barth 2006: separation
%                    strongest at large Ro and Bu ~ 1, least at small Bu), hhat = N h / (f sigma)
%     Fr = H0 / (C_d L_S)  frictional parameter (Signell and Geyer 1991: H / (C_d a))
% each against Q_s, Q_sb,off, EKE and eta across the shoal runs (log R^2 and sign).
%
% Options: as ps_config, and 'wind' (false: no-wind runs only), 'halfwidth' (25 km),
% 'smooth' (1 km), 'selftest' (true: tests on synthetic fields only, no data read).
% The bare shelf (SH_ramp10_noshoal_dx250) is added as a control when it is there.

[o, rest] = opts_(varargin);
if o.selftest, selftest_(); T = []; return; end
c = ps_config(rest{:}); S = ps_style();

% ── the runs, each once, with the first sweep it is in ─────────────────
labs = {}; grp = {};
for s = c.sweeps
    for L = s.labels
        if ~ismember(L{1}, labs), labs{end + 1} = L{1}; grp{end + 1} = s.key; end %#ok<AGROW>
    end
end
bare = 'SH_ramp10_noshoal_dx250';
cb = c; cb.exclude = {};
labs{end + 1} = bare; grp{end + 1} = 'bare';
n = numel(labs);
R = cell(n, 1); ok = false(n, 1);
for k = 1:n
    cc = c; if strcmp(labs{k}, bare), cc = cb; end
    try
        r = ps_run(cc, labs{k});
        if ~o.wind && r.tau ~= 0, continue; end
        R{k} = fd_run_(cc, labs{k}, o); ok(k) = true;
    catch err
        fprintf('explore_form_drag: %s skipped (%s)\n', labs{k}, err.message);
    end
end
R = R(ok); labs = labs(ok); grp = grp(ok); n = numel(R);
if n == 0, error('explore_form_drag: no runs'); end
isb = strcmp(labs, bare)';

% ── the table ───────────────────────────────────────────────────────────
g = @(name) cellfun(@(d) d.(name), R);
T = table(labs(:), grp(:), false(n, 1), 'VariableNames', {'run', 'sweep', 'cape_only'});
for nm = {'Zs', 'Ls', 'v0', 'h', 'sigma', 'F', 'F_ext', 'F_int', 'closure', 'curl', 'lvl', 'Ncol', 'Nblk', ...
          'vb_up', 'Qs', 'Qsb', 'MFy', 'MFx', 'Cor', 'PE', 'Bs', 'res', 'EKE', 'MKE', 'MAPE', 'CBC', 'CBT', ...
          'Abox', 'xl', 'eke_wk', 'mke_wk', 'circ_wk', 'BPT_up', 'BSDT_up', 'BSC_up', 'BPT_dn', 'BSDT_dn', ...
          'BSC_dn', 'BPT_wk', 'BSDT_wk', 'BSC_wk', 'F1'}
    T.(nm{1}) = g(nm{1});
end
f0 = c.f;
T.F_K = (pi / 2) * T.Ls .* (T.Nblk .* T.h .^ 2 .* T.v0 + pi * T.h .* T.v0 .^ 2);
T.F_Kcol = (pi / 2) * T.Ls .* (T.Ncol .* T.h .^ 2 .* T.v0 + pi * T.h .* T.v0 .^ 2);
T.Nh_v0 = T.Nblk .* T.h ./ T.v0;
T.hhat = T.Nblk .* T.h ./ (f0 * T.sigma);
T.QF = T.F ./ (f0 * T.Ls) / 1e3; T.QFW = T.F ./ (f0 * T.xl) / 1e3; T.QCor = T.Cor ./ (f0 * T.xl) / 1e3;
T.P = T.F .* T.v0 ./ T.Abox; T.P_ext = T.F_ext .* T.v0 ./ T.Abox; T.P_int = T.F_int .* T.v0 ./ T.Abox;
T.eta = (T.CBC + T.CBT) ./ T.P;
M0 = NaN; if any(isb), M0 = T.MAPE(isb); end
T.dMAPE = T.MAPE - M0;
sh = ~isb & T.h > 0;

% ── log ────────────────────────────────────────────────────────────────
fprintf('\n════ FORM DRAG ON THE SHOAL (%d runs%s; box y0 +- %g km, x <= x_line) ════\n', n, ...
        repmat(', bare shelf as control', 1, any(isb)), o.halfwidth);
fprintf('\n  PRESSURE REBUILD (top level; check from the level nearest z = -4 m)\n');
fprintf('  %-34s %9s %9s %10s\n', 'run', 'curl frac', 'lvl diff', 'closure m2');
for k = 1:n, fprintf('  %-34s %9.3f %9.3f %10.3g\n', T.run{k}, T.curl(k), T.lvl(k), T.F1(k)); end
fprintf(['  (curl frac: misfit of the least-squares pressure over the rms of the gradient field, 0 for an exact\n' ...
         '   gradient; lvl diff: rms(phi_s from -4 m minus from the top) / rms(phi_s), common cells, means\n' ...
         '   removed; closure: the staircase sum with phi = 1, zero when the box ends have equal depths, then the\n' ...
         '   constant in phi does not enter F; it is removed anyway, phi relative to its box mean)\n']);

fprintf('\n  D1-D2: DRAG, AND THE HYBRID LAW F_K = (pi/2) L_S (N h^2 v0 + pi h v0^2)\n');
fprintf('  %-34s %6s %6s %6s %9s %9s %9s %7s %7s %6s %6s %9s %7s\n', 'run', 'h m', 'v0', 'Nblk', 'F', 'F_ext', ...
        'F_int', 'Ncol', 'vb_up', 'Nh/v0', 'hhat', 'F_K', 'F/F_K');
for k = 1:n
    fprintf('  %-34s %6.2f %6.3f %6.4f %9.3g %9.3g %9.3g %7.4f %7.4f %6.2f %6.2f %9.3g %7.3f\n', T.run{k}, T.h(k), ...
            T.v0(k), T.Nblk(k), T.F(k), T.F_ext(k), T.F_int(k), T.Ncol(k), T.vb_up(k), T.Nh_v0(k), T.hhat(k), ...
            T.F_K(k), T.F(k) / T.F_K(k));
end
fprintf('  (F per rho0, m^4/s^2, > 0 a drag on the northward current; N s^-1 bulk, below the crest (blk) and\n');
fprintf('   whole column, upstream; vb_up the mean near-bottom speed upstream, m/s)\n');
use = sh & T.F > 0 & T.F_K > 0;
if any(use)
    kF = exp(mean(log(T.F(use) ./ T.F_K(use))));
    sp = sqrt(mean((log10(T.F(use) ./ (kF * T.F_K(use)))) .^ 2));
    kc = exp(mean(log(T.F(use) ./ T.F_Kcol(use))));
    fprintf('  one constant: F = %.3g F_K, rms log10 spread %.3f (with the column N: %.3g F_K)\n', kF, sp, kc);
    T.F_Kfit = kF * T.F_K;
else
    kF = NaN; T.F_Kfit = nan(n, 1); fprintf('  no run with F > 0 and F_K > 0: no constant fitted\n');
end
expo_(T, sh, 'v0', 'v0', 'inflow speed', c.ref);
expo_(T, sh, 'Zs', 'h', 'obstacle height h', c.ref);
expo_(T, sh, 'Ls', 'Ls', 'shoal length', c.ref);

fprintf('\n  D1 AS A TRANSPORT, against the measured ones (mSv)\n');
fprintf('  %-34s %8s %8s %8s %8s %8s\n', 'run', 'F/fL_S', 'F/fx_l', 'Q_Cor', 'Q_s', 'Q_sb,off');
for k = 1:n, fprintf('  %-34s %8.2f %8.2f %8.2f %8.2f %8.2f\n', T.run{k}, T.QF(k), T.QFW(k), T.QCor(k), T.Qs(k), T.Qsb(k)); end
fprintf('  log R^2 across the shoal runs: Q_s vs F/fL_S %.2f, Q_sb,off vs F/fx_line %.2f; ratios Q_s/(F/fL_S) %s\n', ...
        r2log_(T.Qs(sh), T.QF(sh)), r2log_(T.Qsb(sh), T.QFW(sh)), sprintf('%.2f ', T.Qs(sh) ./ T.QF(sh)));

fprintf('\n  D4: ALONGSHORE MOMENTUM BUDGET OF THE BOX, per rho0 (m^4/s^2; each term over |F|; bare shelf over the reference''s |F|)\n');
fprintf('  %-34s %9s | %7s %7s %7s %7s %7s %7s | %7s %7s\n', 'run', 'F', 'Cor', 'PE', 'MF_y', 'MF_x', '-Bs', 'resid', ...
        'PE-PE0', 'Cor-C0');
PE0 = 0; C0 = 0; if any(isb), PE0 = T.PE(isb); C0 = T.Cor(isb); end
ir_ = find(strcmp(T.run, c.ref), 1); if isempty(ir_), ir_ = find(sh, 1); end
for k = 1:n
    a = abs(T.F(k)); if a == 0, a = abs(T.F(ir_)); end
    fprintf('  %-34s %9.3g | %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f | %7.2f %7.2f\n', T.run{k}, T.F(k), T.Cor(k) / a, ...
            T.PE(k) / a, T.MFy(k) / a, T.MFx(k) / a, -T.Bs(k) / a, T.res(k) / a, (T.PE(k) - PE0) / a, (T.Cor(k) - C0) / a);
end
fprintf('  (PE0, C0: the bare shelf''s end pressure and Coriolis terms, so PE-PE0 and Cor-C0 are the shoal''s own)\n');
fprintf(['  (MF_y + MF_x + Cor + PE + F - Bs = resid; F carried by the Coriolis force on the net cross-shelf flow\n' ...
         '   if Cor/|F| is near -1; the PE term is the alongshore pressure difference between the box ends)\n']);

fprintf('\n  D4X: THE BUDGET ACROSS LINES x = X, as transports (mSv): T = T_PE + T_F + T_B + T_MF + T_res\n');
fprintf('  %-34s %6s | %7s | %7s %7s %7s %7s %7s\n', 'run', 'X km', 'T', 'T_PE', 'T_F', 'T_B', 'T_MF', 'T_res');
Xl = nan(n, 6);                                           % at x_line: T T_PE T_F T_B T_MF T_res
for k = 1:n
    P = R{k}.prof; xl_ = T.xl(k); Ls_ = T.Ls(k);
    if Ls_ > 0, Xs = [Ls_ / 2, Ls_, (Ls_ + xl_) / 2, xl_]; else, Xs = xl_ * [0.25 0.5 0.75 1]; end
    for q = 1:numel(Xs)
        bd = abs(P.x - Xs(q)) <= 1.5e3; if ~any(bd), [~, i1] = min(abs(P.x - Xs(q))); bd(i1) = true; end
        m_ = @(a) mean(a(bd), 'omitnan');
        v = [m_(P.T), -m_(P.pe) / f0, -m_(P.fd) / f0, m_(P.bs) / f0, -(m_(P.mfy) + m_(P.duv)) / f0, ...
             m_(P.res) / f0] / 1e3;
        if q == numel(Xs), Xl(k, :) = v; end
        nm_ = T.run{k}; if q > 1, nm_ = ''; end
        fprintf('  %-34s %6.1f | %7.2f | %7.2f %7.2f %7.2f %7.2f %7.2f\n', nm_, Xs(q) / 1e3, v);
    end
end
T.Txl = Xl(:, 1); T.Txl_PE = Xl(:, 2); T.Txl_F = Xl(:, 3); T.Txl_B = Xl(:, 4); T.Txl_MF = Xl(:, 5);
T.Qsb_net = cellfun(@(d) d.Qsb_net, R);
fprintf(['  (T: net cross-shore transport through x = X over the box rows, > 0 offshore; T_PE = -(dPE/dX) / f the\n' ...
         '   end-pressure difference, T_F = -(dF/dX) / f the form drag of the shoal''s column (0 past its tip),\n' ...
         '   T_B = (dB/dX) / f the bottom drag (B < 0 on a northward flow), T_MF the momentum flux divergence;\n' ...
         '   means over X +- 1.5 km; the last row of each run is x_line)\n']);
fprintf('  at x_line: %-34s %7s %7s %7s\n', '', 'T', 'Qsb_net', 'Qsb_off');
for k = 1:n, fprintf('             %-34s %7.2f %7.2f %7.2f\n', T.run{k}, T.Txl(k), T.Qsb_net(k), T.Qsb(k)); end
fprintf('  (Q_sb between the strips, all rows; T over the box rows only)\n');
fprintf('  corr across the shoal runs with Q_sb,off:  T %.2f  T_PE %.2f  T_B %.2f  T_MF %.2f;  with Q_sb,net: T %.2f\n', ...
        corr_(T.Qsb(sh), T.Txl(sh)), corr_(T.Qsb(sh), T.Txl_PE(sh)), corr_(T.Qsb(sh), T.Txl_B(sh)), ...
        corr_(T.Qsb(sh), T.Txl_MF(sh)), corr_(T.Qsb_net(sh), T.Txl(sh)));

fprintf('\n  D3: ENERGY, per unit box area (m^3/s^3)\n');
fprintf('  %-34s %9s %9s %9s %9s %8s %9s %9s %8s\n', 'run', 'P=Fv0', 'C_BC', 'C_BT', 'eta', 'P_int/P', ...
        'MAPE-M0', 'EKE', 'wk E/M');
for k = 1:n
    fprintf('  %-34s %9.3g %9.3g %9.3g %9.3g %8.2f %9.3g %9.3g %8.3f\n', T.run{k}, T.P(k), T.CBC(k), T.CBT(k), ...
            T.eta(k), T.P_int(k) / T.P(k), T.dMAPE(k), T.EKE(k), T.eke_wk(k) / T.mke_wk(k));
end
fprintf(['  (eta = (C_BC + C_BT) / P: the share of the shoal''s work that reaches the eddies; MAPE, EKE box means,\n' ...
         '   m^3/s^2; M0 the bare shelf''s MAPE; wk E/M: EKE / MKE in the wake)\n']);
fprintf('  log R^2: -P_int vs MAPE - M0 %.2f; P_ext vs C_BT %.2f; eta vs Nh/v0: corr %.2f (log)\n', ...
        r2log_(T.dMAPE(sh), -T.P_int(sh)), r2log_(T.CBT(sh), T.P_ext(sh)), corr_(log(T.Nh_v0(sh)), log(T.eta(sh))));

fprintf('\n  D6: DEPTH-INTEGRATED VORTICITY SOURCES, area integrals (m^3/s^2); flow turning = BPT - BSDT\n');
fprintf('  %-34s %-6s %10s %10s %10s %10s\n', 'run', 'region', 'BPT', 'BSDT', 'BSC', 'turning');
for k = 1:n
    for rg = {'up', 'dn', 'wk'}
        b1 = T.(['BPT_' rg{1}])(k); b2 = T.(['BSDT_' rg{1}])(k); b3 = T.(['BSC_' rg{1}])(k);
        fprintf('  %-34s %-6s %10.3g %10.3g %10.3g %10.3g\n', T.run{k}, rg{1}, b1, b2, b3, b1 - b2);
    end
    fprintf('  %-34s %-6s wake circulation int zeta dA = %.3g m^2/s\n', '', '', T.circ_wk(k));
end
fprintf(['  (up: upstream flank x <= L_S, y0 - 3 sigma .. y0; dn: y0 .. y0 + 3 sigma; wk: the wake; BSDT with the\n' ...
         '   bottom cell as the boundary layer, an upper bound if the stress spreads higher; > 0 cyclonic)\n']);

% ── D7 regime numbers ──────────────────────────────────────────────────
G = nan(n, 8);                                           % r_root r_tip u_c W H0 Cd Dmid ok
for k = find(sh)'
    try
        cc = c; Fk = ps_fields(cc, T.run{k});
        G(k, :) = regime_(c, T.run{k}, Fk, T.sigma(k), T.xl(k));
    catch err
        fprintf('explore_form_drag: regime numbers for %s skipped (%s)\n', T.run{k}, err.message);
    end
end
T.r_root = G(:, 1); T.r_tip = G(:, 2); T.u_c = G(:, 3); T.W = G(:, 4); T.H0 = G(:, 5);
T.Ro_root = T.u_c ./ (f0 * T.r_root * 1e3); T.Ro_tip = T.u_c ./ (f0 * T.r_tip * 1e3);
T.W_root = T.W ./ T.r_root; T.W_tip = T.W ./ T.r_tip;
T.Ro_s = T.u_c ./ (f0 * T.sigma); T.Bu = T.Nblk .* T.H0 ./ (f0 * T.sigma);
T.Fr = T.H0 ./ (G(:, 6) .* T.Ls);
fprintf('\n  D7: REGIME NUMBERS (isobath at the mid depth between crest and shelf; upstream current y0 - 5..3 sigma)\n');
fprintf('  %-34s %6s %6s %6s %6s | %7s %6s %6s %6s | %6s %6s %6s %6s\n', 'run', 'r_root', 'r_tip', 'u_c', 'W', ...
        'Ro_root', 'Ro_tip', 'W/r_rt', 'W/r_tp', 'Ro_s', 'Bu', 'hhat', 'Fr');
for k = find(sh)'
    fprintf('  %-34s %6.2f %6.2f %6.3f %6.1f | %7.2f %6.2f %6.2f %6.2f | %6.2f %6.2f %6.2f %6.2f\n', T.run{k}, ...
            T.r_root(k), T.r_tip(k), T.u_c(k), T.W(k) / 1e3, T.Ro_root(k), T.Ro_tip(k), T.W_root(k) / 1e3, ...
            T.W_tip(k) / 1e3, T.Ro_s(k), T.Bu(k), T.hhat(k), T.Fr(k));
end
fprintf(['  (r km; u_c m/s, core of the upstream current, max V/h; W km, int V dx / max V; Ro = u_c / (f r);\n' ...
         '   Ro_s = u_c / (f sigma); Bu = N H0 / (f sigma), N the bulk N below the crest; Fr = H0 / (C_d L_S).\n' ...
         '   Thresholds: Ro ~ 1 and W / r ~ 1 for separation at a bend; Bu ~ 1 for the strongest separation)\n']);
W_ = T.W / 1e3;
prs = {'Ro_root', T.Ro_root; 'Ro_tip', T.Ro_tip; 'W/r_root', W_ ./ T.r_root; 'W/r_tip', W_ ./ T.r_tip; ...
       'Ro_s', T.Ro_s; 'Bu', T.Bu; 'hhat', T.hhat; 'Fr', T.Fr; 'Nh/v0', T.Nh_v0};
tgt = {'Q_s', T.Qs; 'Q_sb,off', T.Qsb; 'EKE', T.EKE; 'eta', T.eta};
fprintf('  log R^2 (signed by the slope) of each target on each number, shoal runs:\n  %-10s', '');
for j = 1:size(tgt, 1), fprintf(' %9s', tgt{j, 1}); end
fprintf('   range\n');
for i = 1:size(prs, 1)
    xv = prs{i, 2};
    fprintf('  %-10s', prs{i, 1});
    for j = 1:size(tgt, 1), fprintf(' %9.2f', sr2_(tgt{j, 2}(sh), xv(sh))); end
    xs = xv(sh); xs = xs(isfinite(xs));
    if isempty(xs), fprintf('   -\n'); else, fprintf('   %.3g-%.3g\n', min(xs), max(xs)); end
end
fprintf('  (a number that hardly varies across the runs cannot be tested: see its range)\n');

% ── figure ──────────────────────────────────────────────────────────────
Tn = T(~isb, :);
[fg, pos] = ps_layout([420 420], [420 420], 'gx', 150, 'gy', 120, 'margin', [120 100 40 60]);
iref = find(strcmp(T.run, c.ref), 1); if isempty(iref), iref = find(~isb, 1); end
d = R{iref};
ax = axes(fg, 'Position', pos(1, 1)); hold(ax, 'on');
P = d.pmap * c.rho0;
pcolor(ax, d.xm / 1e3, d.ym / 1e3, P'); shading(ax, 'interp');
colormap(ax, ps_cmap_('balance')); cl = max(abs(P(:)), [], 'omitnan'); if ~(cl > 0), cl = 1; end
clim(ax, [-1 1] * cl);
contour(ax, d.xm / 1e3, d.ym / 1e3, d.hm', S.iso_shoal, 'Color', S.iso_col, 'LineWidth', S.lw_iso_shoal);
cbh = colorbar(ax); cbh.FontSize = S.fs; cbh.Label.String = 'p_b'' (Pa)'; cbh.Label.FontSize = S.fs;
axis(ax, 'tight');
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)', 'title', '(a) Bottom Pressure Anomaly');
ax = axes(fg, 'Position', pos(1, 2));
ps_scatter(ax, Tn, Tn.F_Kfit, Tn.F, S, c, sprintf('%.2g F_K (m^4 s^{-2})', kF), 'Model F (m^4 s^{-2})', ...
           '(b) Form Drag', 'log', true);
ax = axes(fg, 'Position', pos(2, 1)); hold(ax, 'on');
B = [Tn.Cor, Tn.PE, Tn.MFy + Tn.MFx, -Tn.Bs, Tn.res] ./ abs(Tn.F);
bh = bar(ax, B, 'grouped'); cols = [0 0 0.7; 0.7 0 0; 0.3 0.6 0.3; 0.5 0.5 0.5; 0.9 0.6 0.1];
for q = 1:numel(bh), bh(q).FaceColor = cols(q, :); end
yline(ax, -1, 'k--', 'LineWidth', 1.4);
set(ax, 'XTick', 1:height(Tn), 'XTickLabel', short_(Tn.run), 'XTickLabelRotation', 45);
legend(ax, {'Coriolis', 'End Pressure', 'Momentum Flux', 'Bottom Drag', 'Residual'}, 'Location', 'southoutside', ...
       'NumColumns', 3, 'FontSize', S.fs_small);
ps_axes(ax, S, 'ylabel', 'Term / |F|', 'title', '(c) Momentum Budget');
ax = axes(fg, 'Position', pos(2, 2));
ps_scatter(ax, Tn, Tn.Nh_v0, Tn.eta, S, c, 'Nh/v_0', '(C_{BC} + C_{BT}) / P', '(d) Share Reaching Eddies', ...
           'oneone', false);
if all(Tn.eta > 0), set(ax, 'YScale', 'log'); end
yl_ = ylim(ax); plot(ax, [pi pi], yl_, 'k:', 'LineWidth', 1.4);
nm = 'explore_form_drag'; if o.halfwidth ~= 25, nm = sprintf('%s_hw%g', nm, o.halfwidth); end
ps_save(fg, c, nm, S);
pmap_(R, T, isb, c, S, o, f0);
end

% ═════════════════════════════════════════════════════════════════════════
function pmap_(R, T, isb, c, S, o, f0)
% D4P: the shoal's pressure anomaly, each shoal run minus the bare shelf (Pa), at the surface and at
% z ~ -20 m; its peak-to-peak amplitude along y across the box rows, by X, and its offshore decay
% past the tip; the anomaly's end-pressure transport dT_PE(X) = -(pe - pe0) / f. One figure.
ib = find(isb, 1);
if isempty(ib), fprintf('\n  D4P: no bare shelf, no pressure anomaly\n'); return; end
d0 = R{ib}; P0 = d0.prof;
G0s = griddedInterpolant({d0.pmx, d0.pmy}, double(d0.pms), 'linear', 'none');
G020 = griddedInterpolant({d0.pmx, d0.pmy}, double(d0.pm20), 'linear', 'none');
sh = find(~isb & T.h > 0); n = numel(sh);
A = cell(n, 2); dT = cell(n, 1); amp = nan(n, 8);
fprintf(['\n  D4P: THE SHOAL''S PRESSURE ANOMALY, shoal run minus bare shelf x v0 / v0_bare (Pa; each relative to\n' ...
         '  its box mean)\n']);
fprintf('  %-34s | %21s | %21s | %7s %6s %6s | %7s %7s\n', 'run', 'surface: L_S/2 L_S x_l', ...
        'z=-20 m: L_S/2 L_S x_l', 'L_dec', 'R_d', 'sigma', 'dT_PE', 'dT_PE');
fprintf('  %-34s | %21s | %21s | %7s %6s %6s | %7s %7s\n', '', '', '', 'km', 'km', 'km', 'L_S/2', 'x_l');
for q = 1:n
    k = sh(q); d = R{k}; sv = d.v0 / d0.v0;                 % the bare shelf at this run's inflow
    [X, Y] = ndgrid(d.pmx, d.pmy);
    bx = X <= d.xl & abs(Y - d.y0) <= o.halfwidth * 1e3;
    for v = 1:2
        if v == 1, a = double(d.pms) - sv * G0s(X, Y); else, a = double(d.pm20) - sv * G020(X, Y); end
        a = c.rho0 * (a - mean(a(bx & isfinite(a)), 'omitnan'));
        A{q, v} = a;
    end
    pe0 = interp1(P0.x, P0.pe, d.prof.x, 'linear', NaN);
    dT{q} = -(d.prof.pe - sv * pe0) / f0 / 1e3;                                     % mSv
    jr = abs(d.pmy - d.y0) <= o.halfwidth * 1e3;
    ptp = @(a, X_) ptp_(a, d.pmx, jr, X_);
    Xs = [d.Ls / 2, d.Ls, d.xl];
    for j = 1:3, amp(q, j) = ptp(A{q, 1}, Xs(j)); amp(q, 3 + j) = ptp(A{q, 2}, Xs(j)); end
    xf = d.pmx(d.pmx >= d.Ls + 2e3 & d.pmx <= min(d.xl + 30e3, max(d.pmx)));
    af = arrayfun(@(X_) ptp(A{q, 1}, X_), xf); okf = af > 0 & isfinite(af);
    Ld = NaN; if nnz(okf) > 3, pf = polyfit(xf(okf), log(af(okf)), 1); Ld = -1 / pf(1); end
    Rd = T.Ncol(k) * d.H0 / f0;
    m_ = @(X_) mean(dT{q}(abs(d.prof.x - X_) <= 1.5e3), 'omitnan');
    fprintf('  %-34s | %6.2f %6.2f %7.2f | %6.2f %6.2f %7.2f | %7.1f %6.1f %6.1f | %7.2f %7.2f\n', T.run{k}, ...
            amp(q, 1:6), Ld / 1e3, Rd / 1e3, d.sigma / 1e3, m_(Xs(1)), m_(Xs(3)));
    amp(q, 7) = Ld; amp(q, 8) = Rd;
end
fprintf(['  (amplitudes: peak-to-peak along y over the box rows of the column at X, mean over X +- 1.5 km;\n' ...
         '   L_dec: e-folding of the surface amplitude from L_S + 2 km to x_line + 30 km, > 0 decaying offshore;\n' ...
         '   R_d = N H0 / f with the upstream column N; dT_PE: the anomaly''s end-pressure transport, mSv, > 0 offshore;\n' ...
         '   the bare shelf is scaled by v0 / v0_bare, its geostrophic part linear in v0: exact for a barotropic\n' ...
         '   inflow, approximate for the plume''s density part)\n']);

% figure: the reference's maps, dT_PE(X) and the anomaly along x_line
q0 = find(strcmp(T.run(sh), c.ref), 1); if isempty(q0), q0 = 1; end
d = R{sh(q0)};
[fg, pos] = ps_layout([420 420], [420 420], 'gx', 190, 'gy', 120, 'margin', [120 100 130 60]);
iy = abs(d.pmy - d.y0) <= 60e3; xm = d.pmx / 1e3; ym = (d.pmy(iy) - d.y0) / 1e3;
ttl = {sprintf('(a) Surface p'' (%s)', 'Reference'), sprintf('(b) p'' at z = %.0f m', d.pz20)};
for v = 1:2
    ax = axes(fg, 'Position', pos(1, v)); hold(ax, 'on');
    a = A{q0, v}(:, iy);
    pcolor(ax, xm, ym, a'); shading(ax, 'interp');
    colormap(ax, ps_cmap_('balance')); cl = max(abs(a(:)), [], 'omitnan'); if ~(cl > 0), cl = 1; end
    clim(ax, [-1 1] * cl);
    contour(ax, xm, ym, double(d.hf(:, iy))', S.iso_shoal, 'Color', S.iso_col, 'LineWidth', S.lw_iso_shoal);
    hy = o.halfwidth;
    plot(ax, [0 d.xl d.xl 0 0] / 1e3, [-hy -hy hy hy -hy], 'k--', 'LineWidth', 1.4);
    cbh = colorbar(ax); cbh.FontSize = S.fs; cbh.Label.String = 'p'' (Pa)'; cbh.Label.FontSize = S.fs;
    axis(ax, 'tight');
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y - y_0 (km)', 'title', ttl{v});
end
ax1 = axes(fg, 'Position', pos(2, 1)); hold(ax1, 'on');
ax2 = axes(fg, 'Position', pos(2, 2)); hold(ax2, 'on');
[cols, sty] = runcols_(T.sweep(sh), T.run(sh), c.ref, S);
hl = gobjects(n, 1);
for q = 1:n
    d = R{sh(q)}; lw = S.lw_line; if q == q0, lw = lw + 1; end
    hl(q) = plot(ax1, d.prof.x / 1e3, dT{q}, sty{q}, 'Color', cols(q, :), 'LineWidth', lw);
    jr = abs(d.pmy - d.y0) <= 60e3; ix = abs(d.pmx - d.xl) <= 1.5e3;
    plot(ax2, (d.pmy(jr) - d.y0) / 1e3, mean(A{q, 1}(ix, jr), 1, 'omitnan'), sty{q}, 'Color', cols(q, :), 'LineWidth', lw);
end
yline(ax1, 0, 'k:', 'LineWidth', 1.2); yline(ax2, 0, 'k:', 'LineWidth', 1.2);
xline(ax1, R{sh(q0)}.xl / 1e3, 'k--', 'LineWidth', 1.4); xline(ax2, [-1 1] * o.halfwidth, 'k--', 'LineWidth', 1.4);
legend(ax1, hl, short_(T.run(sh)), 'Location', 'northeast', 'FontSize', S.fs_small);
ps_axes(ax1, S, 'xlabel', 'X (km)', 'ylabel', '\DeltaT_{PE} (mSv)', 'title', '(c) End-Pressure Transport');
ps_axes(ax2, S, 'xlabel', 'y - y_0 (km)', 'ylabel', 'Surface p'' (Pa)', 'title', '(d) Along x = x_{line}');
grid(ax1, 'on'); grid(ax2, 'on'); set([ax1 ax2], 'GridAlpha', 0.12);
nm = 'explore_form_drag_pmap'; if o.halfwidth ~= 25, nm = sprintf('%s_hw%g', nm, o.halfwidth); end
ps_save(fg, c, nm, S);
end

function a = ptp_(A, x, jr, X)
% peak-to-peak along the rows jr of the columns within X +- 1.5 km (their mean)
ix = abs(x - X) <= 1.5e3; if ~any(ix), [~, i1] = min(abs(x - X)); ix(i1) = true; end
p = mean(A(ix, jr), 1, 'omitnan'); a = max(p) - min(p);
end

function [cols, sty] = runcols_(grp, runs, ref, S)
% one colour per sweep, line style by order within it; the reference black
n = numel(runs); cols = zeros(n, 3); sty = repmat({'-'}, n, 1); ls = {'-', '--', '-.', ':'}; cnt = struct();
for q = 1:n
    if strcmp(runs{q}, ref), cols(q, :) = [0 0 0]; continue; end
    key = grp{q}; if isfield(S.sweep_col, key), cols(q, :) = S.sweep_col.(key); else, cols(q, :) = S.cape; end
    if ~isfield(cnt, key), cnt.(key) = 0; end
    cnt.(key) = cnt.(key) + 1; sty{q} = ls{min(cnt.(key), 4)};
end
end

% ═════════════════════════════════════════════════════════════════════════
function [o, rest] = opts_(a)
o = struct('wind', false, 'halfwidth', 25, 'smooth', 1, 'selftest', false);
keep = true(size(a));
for k = 1:2:numel(a) - 1
    key = lower(a{k});
    if isfield(o, key), o.(key) = a{k + 1}; keep(k:k + 1) = false; end
end
rest = a(keep);
end

function d = fd_run_(c, label, o)
% one run's diagnostics, cached
r = ps_run(c, label);
cf = fullfile(c.cache, ['formdrag_' label '.mat']);
if ~c.refresh && isfile(cf)
    L = load(cf, 'd');
    if isfield(L.d, 'ver') && L.d.ver == 4 && L.d.stamp == r.stamp && isequal(L.d.span, c.span) ...
            && L.d.Xmax == c.Xmax && L.d.halfwidth == o.halfwidth && L.d.smooth == o.smooth
        d = L.d; return;
    end
end
fprintf('explore_form_drag: %s (days %g-%g, %d windows) ... ', label, r.days, numel(r.use)); t0 = tic;
F = ps_fields(c, label); M = ps_energy_maps(c, label);
f0 = c.f; rho0 = c.rho0;
fa = r.favg; nx = r.nx; ny = numel(r.y); nz = numel(r.z);
x = r.x(1:nx); y = r.y; z = r.z; dz = r.dz(:); dx = r.dx; dy = r.dy;
info = ncinfo(fa); have = {info.Variables.Name};
pick = @(a) a{find(ismember(a, have), 1)};
nu = pick({'u_c', 'u'}); nv = pick({'v_c', 'v'});
hasb = ismember('b', have);
g = 9.80665; buoy = @(T_, S_) g * (M.alpha * T_ - M.beta * S_);

% the box and its rows
Wy = o.halfwidth * 1e3; s0 = c.strip * 1e3;
[~, ja] = min(abs(y - max(r.y0 - Wy, s0))); [~, jb] = min(abs(y - min(r.y0 + Wy, r.Ly - s0)));
ixl = min(r.ixl, nx);
[~, kc] = min(abs(z + 4)); kc = max(kc, 2);
Kt = (kc - 1):nz; nk = numel(Kt);

% ── time means ──────────────────────────────────────────────────────────
z3 = zeros(nx, ny, nz); u3 = z3; v3 = z3; T3 = z3; b3 = z3;
zt = zeros(nx, ny, nk); uu = zt; vv = zt; uv = zt; uw = zt; vw = zt;
vva = zeros(nx, nz); vvb = zeros(nx, nz); uvx = zeros(ny, nz);
nbx = jb - ja + 1; uvb = zeros(nx, nbx, nz);                % <uv> on the box rows, full depth (D4X)
rd = @(name, m) double(ncread(fa, name, [1 1 1 m], [nx ny nz 1]));
rt = @(name, m) double(ncread(fa, name, [1 1 Kt(1) m], [nx ny nk 1]));
nw = numel(r.use);
for m = r.use(:)'
    u3 = u3 + rd(nu, m) / nw; v3 = v3 + rd(nv, m) / nw;
    Tm = rd('T', m); T3 = T3 + Tm / nw;
    if hasb, b3 = b3 + rd('b', m) / nw; else, b3 = b3 + buoy(Tm, rd('S', m)) / nw; end
    uu = uu + rt('uu', m) / nw; vv = vv + rt('vv', m) / nw; uv = uv + rt('uv', m) / nw;
    uw = uw + rt('uw', m) / nw; vw = vw + rt('vw', m) / nw;
    vva = vva + squeeze(double(ncread(fa, 'vv', [1 ja 1 m], [nx 1 nz 1]))) / nw;
    vvb = vvb + squeeze(double(ncread(fa, 'vv', [1 jb 1 m], [nx 1 nz 1]))) / nw;
    uvx = uvx + squeeze(double(ncread(fa, 'uv', [ixl 1 1 m], [1 ny nz 1]))) / nw;
    uvb = uvb + double(ncread(fa, 'uv', [1 ja 1 m], [nx nbx nz 1])) / nw;
end
clear Tm
wet = T3 ~= 0; clear T3
b0 = reshape(M.b0(:), 1, 1, []);
bp = b3 - b0; bp(~wet) = 0; clear b3
u3(~wet) = 0; v3(~wet) = 0;
dz3 = reshape(dz, 1, 1, []);
Bc = zeros(nx, ny, nz);                                  % int_{z_k}^0 b' dz (centre of cell k)
Bc(:, :, nz) = bp(:, :, nz) * dz(nz) / 2;
for k = nz - 1:-1:1, Bc(:, :, k) = Bc(:, :, k + 1) + (bp(:, :, k + 1) * dz(k + 1) + bp(:, :, k) * dz(k)) / 2; end

% ── the surface pressure, top level and the check level ────────────────
dom = false(nx, ny); dom(:, y >= s0 & y <= r.Ly - s0) = true;
[phit, curl] = level_phi_(nz, Kt, u3, v3, uu, vv, uv, uw, vw, wet, dz, dx, dy, f0, dom);
phis = phit + bp(:, :, nz) * dz(nz) / 2;
phis = fill_(phis, wet(:, :, nz) & dom);
[phic, ~] = level_phi_(kc, Kt, u3, v3, uu, vv, uv, uw, vw, wet, dz, dx, dy, f0, dom);
phis_c = phic + Bc(:, :, kc);
cm = isfinite(phis_c) & isfinite(phis) & dom;
a1 = phis(cm) - mean(phis(cm)); a2 = phis_c(cm) - mean(phis_c(cm));
lvl = sqrt(mean((a2 - a1) .^ 2)) / sqrt(mean(a1 .^ 2));
clear uu vv uv uw vw

% 3-D pressure, relative to the box mean of phi_s
bx = false(nx, ny); bx(1:ixl, ja:jb) = true;
phis = phis - mean(phis(bx & isfinite(phis)), 'omitnan');
phi3 = phis - Bc; phi3(~wet) = NaN;

% ── D1 form drag ────────────────────────────────────────────────────────
irng = 1:ixl; jrng = ja:jb;
Fd = faces_(phi3, wet, dz, dx, irng, jrng);
Fe = faces_(repmat(phis, 1, 1, nz), wet, dz, dx, irng, jrng);
Fi = faces_(-Bc, wet, dz, dx, irng, jrng);
F1 = faces_(ones(nx, ny, nz), wet, dz, dx, irng, jrng);
[~, Fx] = faces_(phi3, wet, dz, dx, irng, jrng);

% ── bottom cell fields ──────────────────────────────────────────────────
[~, kb] = max(wet, [], 3); land = ~any(wet, 3); kb(land) = 1;
ind = sub2ind([nx ny nz], repmat((1:nx)', 1, ny), repmat(1:ny, nx, 1), kb);
ub = u3(ind); vb = v3(ind); dzb = dz(kb); ub(land) = NaN; vb(land) = NaN;
phib = phis - Bc(ind) - bp(ind) .* dzb / 2; phib(land) = NaN;
hw = sum(wet .* dz3, 3); hw(land) = NaN;
sb = F.sb(1:nx, :); Cd = F.Cd;
Dx = -Cd * sb .* ub; Dy = -Cd * sb .* vb;

% ── D4 momentum budget ─────────────────────────────────────────────────
wa = squeeze(wet(1:ixl, ja, :)); wb = squeeze(wet(1:ixl, jb, :)); wx = squeeze(wet(ixl, ja:jb, :));
MFy = (sum(vvb(1:ixl, :) .* wb .* dz', 'all') - sum(vva(1:ixl, :) .* wa .* dz', 'all')) * dx;
MFx = sum(uvx(ja:jb, :) .* wx .* dz', 'all') * dy;
Cor = f0 * sum(u3(1:ixl, ja:jb, :) .* dz3, 'all') * dx * dy;
pa = squeeze(phi3(1:ixl, ja, :)); pb = squeeze(phi3(1:ixl, jb, :)); pa(~wa) = 0; pb(~wb) = 0;
PE = (sum(pb .* dz', 'all') - sum(pa .* dz', 'all')) * dx;
Dyb = Dy(1:ixl, ja:jb); Bs = sum(Dyb(isfinite(Dyb))) * dx * dy;
res = MFy + MFx + Cor + PE + Fd - Bs;
% D4X: per unit X, columns 1..ixl
wbx = wet(1:ixl, ja:jb, :);
P = struct('x', x(1:ixl));
P.T = squeeze(sum(u3(1:ixl, ja:jb, :) .* wbx .* dz3, [2 3])) * dy;                     % m^3/s
P.pe = sum((pb - pa) .* dz', 2);
P.fd = Fx(:) / dx;
P.bs = sum(Dyb, 2, 'omitnan') * dy;
P.mfy = sum(vvb(1:ixl, :) .* wb .* dz', 2) - sum(vva(1:ixl, :) .* wa .* dz', 2);
uvf = squeeze(sum(uvb(1:ixl, :, :) .* wbx .* dz3, [2 3])) * dy;                     % <uv> flux through x = X
P.duv = gradient([0; uvf], dx); P.duv = P.duv(2:end);                                % coast: no flux
P.res = f0 * P.T + P.pe + P.fd - P.bs + P.mfy + P.duv;
clear uvb

% ── upstream stratification and near-bottom speed ──────────────────────
Ls = r.Ls_km * 1e3; sig = r.sigma;
iu = x <= max(min(Ls, r.x_line), 5e3); ju = y >= r.y0 - Wy & y <= r.y0 - 3 * sig;
if ~any(ju), ju = y >= r.y0 - Wy & y <= r.y0 - sig; end
[Ncol, Nblk] = deal(NaN); vbu = NaN;
n2c = []; n2b = [];
[~, kz] = min(abs(z - r.Zs));
for i = find(iu)'
    for j = find(ju)'
        if land(i, j), continue; end
        k1 = kb(i, j); zb = z(k1); bb_ = bp(i, j, k1) + M.b0(k1);          % total buoyancy
        if nz > k1, n2c(end + 1) = (bp(i, j, nz) + M.b0(nz) - bb_) / (z(nz) - zb); end %#ok<AGROW>
        if kz > k1 && z(kz) - zb > 1, n2b(end + 1) = (bp(i, j, kz) + M.b0(kz) - bb_) / (z(kz) - zb); end %#ok<AGROW>
    end
end
if ~isempty(n2c), Ncol = sqrt(max(mean(n2c), 0)); end
if ~isempty(n2b), Nblk = sqrt(max(mean(n2b), 0)); end
sp = hypot(ub(iu, ju), vb(iu, ju)); vbu = mean(sp(isfinite(sp)));

% ── D3 energy, box and wake ─────────────────────────────────────────────
box = (M.x(:) <= r.x_line) & (M.y(:)' >= s0 & M.y(:)' <= r.Ly - s0);
am = @(A, msk) mean(A(msk & isfinite(A)), 'omitnan') / rho0;
wk = (M.x(:) <= Ls + 5e3) & (M.y(:)' >= r.y0 + 3 * sig & M.y(:)' <= r.y0 + 30e3);

% ── D6 vorticity ────────────────────────────────────────────────────────
ns = max(o.smooth * 1e3 / dx, 0.5);
hm = ~land;
hs = smooth_(hw, hm, ns); ps = smooth_(phib, hm, ns);
Dxs = smooth_(Dx, hm, ns); Dys = smooth_(Dy, hm, ns); dzs = smooth_(dzb, hm, ns);
[hy, hx] = gradient(hs, dy, dx); [py, px] = gradient(ps, dy, dx);
[~, Dyx] = gradient(Dys, dy, dx); [Dxy, ~] = gradient(Dxs, dy, dx);
BPT = px .* hy - py .* hx; BSC = Dyx - Dxy; BSDT = (Dxs .* hy - Dys .* hx) ./ dzs;
reg.up = (x <= Ls) & (y' >= r.y0 - 3 * sig & y' <= r.y0);
reg.dn = (x <= Ls) & (y' >= r.y0 & y' <= r.y0 + 3 * sig);
reg.wk = (x <= Ls + 5e3) & (y' >= r.y0 + 3 * sig & y' <= r.y0 + 30e3);
ai = @(A, msk) sum(A(msk & isfinite(A))) * dx * dy;
Ub = sum(u3 .* dz3, 3) ./ hw; Vb_ = sum(v3 .* dz3, 3) ./ hw;
[~, dVdx] = gradient(Vb_, dy, dx); [dUdy, ~] = gradient(Ub, dy, dx);

% ── store ───────────────────────────────────────────────────────────────
d = struct('ver', 4, 'stamp', r.stamp, 'span', c.span, 'Xmax', c.Xmax, 'halfwidth', o.halfwidth, 'smooth', o.smooth);
d.Zs = r.Zs; d.Ls = Ls; d.v0 = r.v0; d.h = -r.Zsh + r.Zs; d.sigma = sig; d.xl = r.x_line;
d.F = Fd; d.F_ext = Fe; d.F_int = Fi; d.F1 = F1; d.Fx = Fx; d.closure = F1;
d.curl = curl; d.lvl = lvl; d.Ncol = Ncol; d.Nblk = Nblk; d.vb_up = vbu;
bw = r.b; if bw <= 0, bw = 2 * sig; end                % as explore_eke_pathways (no cape: 2 sigma)
jf = F.y >= r.y0 - bw & F.y <= r.y0; iX = F.x <= 65e3;
Qo = sum(F.U(iX, jf), 2) * dy / 1e3; Qo(~isfinite(Qo)) = 0;
d.Qs = max(Qo); d.Qsb = F.Qsb_off;
d.prof = P; d.Qsb_net = F.Qsb_net;
d.MFy = MFy; d.MFx = MFx; d.Cor = Cor; d.PE = PE; d.Bs = Bs; d.res = res;
d.EKE = am(M.EKE, box); d.MKE = am(M.MKE, box); d.MAPE = am(M.MAPE, box); d.CBC = am(M.CBC, box); d.CBT = am(M.CBT, box);
d.Abox = r.x_line * (r.Ly - 2 * s0);
d.eke_wk = am(M.EKE, wk); d.mke_wk = am(M.MKE, wk);
d.circ_wk = ai(dVdx - dUdy, reg.wk);
for rg = {'up', 'dn', 'wk'}
    d.(['BPT_' rg{1}]) = ai(BPT, reg.(rg{1})); d.(['BSDT_' rg{1}]) = ai(BSDT, reg.(rg{1}));
    d.(['BSC_' rg{1}]) = ai(BSC, reg.(rg{1}));
end
% the map for the figure: the box, bottom pressure minus its mean along y at each x
% (the cross-shelf geostrophic tilt), per rho0
pm = phib(1:ixl, ja:jb); pm = pm - mean(pm, 2, 'omitnan');
d.pmap = pm; d.xm = x(1:ixl); d.ym = y(ja:jb); d.hm = hw(1:ixl, ja:jb);
% D4P: the full maps between the strips, per rho0, relative to the box mean of phi_s: the surface
% pressure and the pressure at the level nearest z = -20 m (below every crest; land NaN)
jd = find(dom(1, :)); [~, k20] = min(abs(z + 20));
d.H0 = -r.Zsh; d.y0 = r.y0; d.pmx = x(:); d.pmy = y(jd); d.pz20 = z(k20);
ps_ = phis; ps_(~wet(:, :, nz)) = NaN; d.pms = single(ps_(:, jd));
d.pm20 = single(phi3(:, jd, k20)); d.hf = single(hw(:, jd));
save(cf, 'd', '-v7.3');
fprintf('%.0f s\n', toc(t0));
end

% ═════════════════════════════════════════════════════════════════════════
function [phi, curl] = level_phi_(k, Kt, u3, v3, uu, vv, uv, uw, vw, wet, dz, dx, dy, f0, dom)
% the pressure (per rho0) at level k from its time-mean momentum balance, least squares
q = find(Kt == k); wk = wet(:, :, k);
nz = size(wet, 3);
Ax = ddim_(uu(:, :, q), wk, dx, 1) + ddim_(uv(:, :, q), wk, dy, 2) + vflux_(uw, q, k, nz, wet, dz);
Ay = ddim_(uv(:, :, q), wk, dx, 1) + ddim_(vv(:, :, q), wk, dy, 2) + vflux_(vw, q, k, nz, wet, dz);
Gx = f0 * v3(:, :, k) - Ax; Gy = -f0 * u3(:, :, k) - Ay;
mask = wk & dom & isfinite(Gx) & isfinite(Gy);
[phi, curl] = solve_phi_(Gx, Gy, mask, dx, dy);
end

function D = vflux_(fw, q, k, nz, wet, dz)
% d<fw>/dz at level k (the q-th of the read levels): 0 at the lid, the bed's cells left out (NaN)
top = zeros(size(wet, 1), size(wet, 2));
if k < nz, top = 0.5 * (fw(:, :, q) + fw(:, :, q + 1)); end
if q > 1
    bot = 0.5 * (fw(:, :, q) + fw(:, :, q - 1));
else
    bot = nan(size(top));
end
bot(~wet(:, :, max(k - 1, 1))) = NaN;          % the bottom cell: its bed stress is not known here
D = (top - bot) / dz(k);
end

function D = ddim_(A, wet, h, dim)
% d A / d(dim) on a masked grid: centred, one-sided at the mask's edge, NaN where isolated
if dim == 2, A = A.'; wet = wet.'; end
[n1, n2] = size(A); D = nan(n1, n2);
Ap = [A(2:end, :); nan(1, n2)]; Am = [nan(1, n2); A(1:end - 1, :)];
wp = [wet(2:end, :); false(1, n2)]; wm = [false(1, n2); wet(1:end - 1, :)];
cen = wet & wp & wm; D(cen) = (Ap(cen) - Am(cen)) / (2 * h);
fw = wet & wp & ~wm; D(fw) = (Ap(fw) - A(fw)) / h;
bw = wet & ~wp & wm; D(bw) = (A(bw) - Am(bw)) / h;
if dim == 2, D = D.'; end
end

function [phi, curl] = solve_phi_(Gx, Gy, mask, dx, dy)
% least-squares phi with grad phi = (Gx, Gy) on the cells of mask (its largest connected part)
sz = size(mask);
[a, b] = pairs_(mask, 1); [a2, b2] = pairs_(mask, 2);
gr = graph([a; a2], [b; b2], [], prod(sz));
cc = conncomp(gr); cc(~mask(:)) = 0;
cnt = accumarray(cc(cc > 0)', 1); [~, big] = max(cnt);
mask = reshape(cc == big, sz);
idx = zeros(sz); idx(mask) = 1:nnz(mask); N = nnz(mask);
[a, b] = pairs_(mask, 1); [a2, b2] = pairs_(mask, 2);
rx = dx * (Gx(a) + Gx(b)) / 2; ry = dy * (Gy(a2) + Gy(b2)) / 2;
ne = numel(a) + numel(a2);
A = sparse([(1:ne)'; (1:ne)'], [idx([b; b2]); idx([a; a2])], [ones(ne, 1); -ones(ne, 1)], ne, N);
A = [A; sparse(1, 1, 1, 1, N)]; rhs = [rx; ry; 0];
p = (A' * A) \ (A' * rhs);
curl = norm(A * p - rhs) / norm(rhs);
phi = nan(sz); phi(mask) = p;
end

function [a, b] = pairs_(mask, dim)
% linear indices of neighbouring cells (a, then b one step along dim), both in mask
sz = size(mask);
if dim == 1
    m = mask(1:end - 1, :) & mask(2:end, :); [I, J] = find(m); a = sub2ind(sz, I, J); b = sub2ind(sz, I + 1, J);
else
    m = mask(:, 1:end - 1) & mask(:, 2:end); [I, J] = find(m); a = sub2ind(sz, I, J); b = sub2ind(sz, I, J + 1);
end
end

function A = fill_(A, wet)
% wet cells where A is NaN take the mean of their filled neighbours, repeatedly
for it = 1:500
    miss = wet & ~isfinite(A);
    if ~any(miss(:)), break; end
    s = zeros(size(A)); n = zeros(size(A)); Af = A; Af(~isfinite(Af)) = 0; fin = isfinite(A);
    s(2:end, :) = s(2:end, :) + Af(1:end - 1, :); n(2:end, :) = n(2:end, :) + fin(1:end - 1, :);
    s(1:end - 1, :) = s(1:end - 1, :) + Af(2:end, :); n(1:end - 1, :) = n(1:end - 1, :) + fin(2:end, :);
    s(:, 2:end) = s(:, 2:end) + Af(:, 1:end - 1); n(:, 2:end) = n(:, 2:end) + fin(:, 1:end - 1);
    s(:, 1:end - 1) = s(:, 1:end - 1) + Af(:, 2:end); n(:, 1:end - 1) = n(:, 1:end - 1) + fin(:, 2:end);
    put = miss & n > 0;
    if ~any(put(:)), break; end
    A(put) = s(put) ./ n(put);
end
end

function [Fs, Fx] = faces_(phi3, wet, dz, dx, irng, jrng)
% y-force on the solid of the box (per rho0): wet cell, solid north, +phi dz dx; solid south, -phi dz dx
Fx = zeros(numel(irng), 1); dz3 = reshape(dz, 1, 1, []);
P = phi3(irng, jrng, :); W = wet(irng, jrng, :); P(~W) = 0;
n_ = W(:, 1:end - 1, :) & ~W(:, 2:end, :);            % wet j, solid j + 1
s_ = ~W(:, 1:end - 1, :) & W(:, 2:end, :);            % solid j, wet j + 1
c = (P(:, 1:end - 1, :) .* n_ - P(:, 2:end, :) .* s_) .* dz3 * dx;
Fx(:) = sum(c, [2 3]); Fs = sum(Fx);
end

function S = smooth_(A, msk, ns)
% Gaussian smoothing over ns cells (e-folding), masked; NaN outside msk
h = ceil(3 * ns); [X, Y] = ndgrid(-h:h); K = exp(-(X .^ 2 + Y .^ 2) / (2 * ns ^ 2));
A0 = A; A0(~msk | ~isfinite(A)) = 0; m = double(msk & isfinite(A));
S = conv2(A0, K, 'same') ./ conv2(m, K, 'same'); S(~msk) = NaN;
end

function m = ps_cmap_(name)
try, m = cmocean(name, 256); catch, t = linspace(0, 1, 128)'; m = [[0.09 0.25 0.55] + (1 - [0.09 0.25 0.55]) .* t; 1 - (1 - [0.55 0.10 0.10]) .* t]; end
end

function s = short_(runs)
s = regexprep(runs, '^SH_ramp10_', ''); s = regexprep(s, '_sig5_dx250(_100d)?', ''); s = regexprep(s, '_dx250', '');
s = strrep(s, '_', ' ');
end

function expo_(T, sh, key, var, name, refname)
% the sweep's runs and the reference (listed under the first sweep only)
ref = find(sh & strcmp(T.run, refname), 1);
sel = sh & strcmp(T.sweep, key); if ~isempty(ref), sel(ref) = true; end
xv = T.(var)(sel); if strcmp(var, 'Zs'), xv = T.h(sel); end
if nnz(sel) < 2 || numel(unique(xv)) < 2 || any(~isfinite(T.F_K(sel))) || any(T.F(sel) <= 0), fprintf('  %s: too few runs for an exponent\n', name); return; end
pm = polyfit(log(xv), log(T.F(sel)), 1); pk = polyfit(log(xv), log(T.F_K(sel)), 1);
fprintf('  exponent of F in %s (%d runs): model %.2f, hybrid law %.2f (linear 1, quadratic in v0 2; h: 1 to 2)\n', ...
        name, nnz(sel), pm(1), pk(1));
end

function r = r2log_(y, x)
ok = isfinite(x) & isfinite(y) & x > 0 & y > 0;
if nnz(ok) < 3, r = NaN; return; end
r = corr_(log(x(ok)), log(y(ok))) ^ 2;
end

function r = corr_(a, b)
ok = isfinite(a) & isfinite(b);
if nnz(ok) < 3, r = NaN; return; end
C = corrcoef(a(ok), b(ok)); r = C(1, 2);
end

% ═════════════════════════════════════════════════════════════════════════
function G = regime_(c, label, F, sig, xl)
% [r_root r_tip u_c W H0 Cd Dmid 1]: the isobath radii on the analytic bottom (km) and the
% upstream current (m/s, m), see D7
q = ps_bottom(c, label);
if q.Zs <= q.h_deep, error('no shoal'); end
H0 = -q.Zsh; D = (-q.Zs + H0) / 2;                      % the mid-depth isobath (m)
[rr, rt] = isobath_radii_(q, D);
% upstream current, from the time-mean depth-integrated V
jj = F.y >= q.y0 * 1e3 - 5 * sig & F.y <= q.y0 * 1e3 - 3 * sig;
if ~any(jj), [~, j1] = min(abs(F.y - (q.y0 * 1e3 - 4 * sig))); jj = false(size(F.y)); jj(j1) = true; end
ix = F.x <= xl;
V = mean(F.V(ix, jj), 2, 'omitnan'); h = mean(F.h(ix, jj), 2, 'omitnan');
V(~isfinite(V)) = 0;
dxF = F.x(2) - F.x(1);
[Vm, im] = max(V); u_c = Vm / h(im); W = sum(max(V, 0)) * dxF / Vm;
G = [rr, rt, u_c, W, H0, F.Cd, D, 1];
end

function [rr, rt] = isobath_radii_(q, D)
% least radius of curvature (km) of the isobath z = -D on the analytic bottom: at the
% root of the shoal's upstream flank (y <= y0, x < half the isobath's reach) and at the tip
xv = 0:0.1:(q.x_break - 2 * q.rise_width); yv = (q.y0 - 6 * q.sigma):0.1:(q.y0 + 6 * q.sigma);
[X, Y] = meshgrid(xv, yv);
Z = -capeprofile_bottom(X, Y, q);
C = contourc(xv, yv, Z, [D D]);
best = []; i = 1;
while i < size(C, 2)
    m = C(2, i); seg = C(:, i + 1:i + m);
    if size(seg, 2) > size(best, 2), best = seg; end
    i = i + m + 1;
end
if size(best, 2) < 10, rr = NaN; rt = NaN; return; end
s = [0, cumsum(hypot(diff(best(1, :)), diff(best(2, :))))];
[s, iu] = unique(s); best = best(:, iu);
ds = 0.05; si = 0:ds:s(end);
xs = interp1(s, best(1, :), si); ys = interp1(s, best(2, :), si);
w = max(round(0.5 / ds), 3); xs = movmean(xs, w); ys = movmean(ys, w);
x1 = gradient(xs, ds); y1 = gradient(ys, ds); x2 = gradient(x1, ds); y2 = gradient(y1, ds);
kap = abs(x1 .* y2 - y1 .* x2) ./ max((x1 .^ 2 + y1 .^ 2) .^ 1.5, eps);
e = 2 * w; kap([1:e, end - e + 1:end]) = 0;            % the contour's cut ends
xt = max(xs);
k1 = kap; k1(~(ys <= q.y0 & xs < xt / 2)) = 0; rr = 1 / max(k1);
k2 = kap; k2(~(xs >= xt / 2)) = 0; rt = 1 / max(k2);
end

function r = sr2_(y, x)
% log R^2, with the sign of the fitted slope
y = y(:); x = x(:); ok = isfinite(x) & isfinite(y) & x > 0 & y > 0;
if nnz(ok) < 3 || numel(unique(x(ok))) < 2, r = NaN; return; end
X = log(x(ok)); Y = log(y(ok)); p = polyfit(X, Y, 1);
r = sign(p(1)) * (1 - sum((Y - polyval(p, X)) .^ 2) / sum((Y - mean(Y)) .^ 2));
end

function selftest_()
% the numerical pieces on synthetic fields with known answers
fprintf('explore_form_drag selftest\n');
% 1. least-squares pressure from an exact gradient, on a domain with a hole and a coast
nx = 80; ny = 60; dx = 250; dy = 250;
[X, Y] = ndgrid((0:nx - 1) * dx, (0:ny - 1) * dy);
phi = 0.3 * sin(X / 4e3) .* cos(Y / 3e3) + 2e-5 * X;
mask = true(nx, ny); mask(30:40, 20:35) = false; mask(1, :) = false;
Gx = ddim_(phi, mask, dx, 1); Gy = ddim_(phi, mask, dy, 2);
[p, cu] = solve_phi_(Gx, Gy, mask, dx, dy);
e = p(mask) - phi(mask); e = e - mean(e);
fprintf('  1. pressure rebuild: rms error / rms phi = %.2e, curl frac %.2e (expect ~1e-3, discretization)\n', ...
        sqrt(mean(e .^ 2)) / std(phi(mask)), cu);
% 2. the staircase force: phi = c y, uniform; the force on a bump is -c V (Archimedes along y)
nz = 30; dz = 1 * ones(nz, 1); zc = -nz + 0.5 + (0:nz - 1)';
H = 25 - 15 * exp(-((X - 10e3) .^ 2 / (2 * 4e3 ^ 2) + (Y - 7.5e3) .^ 2 / (2 * 2e3 ^ 2)));
H(:, 1) = 25; H(:, end) = 25;                           % equal depths at the ends
wet = reshape(zc, 1, 1, []) > -H;
cg = 3e-6; phi3 = repmat(cg * Y, 1, 1, nz);
Fs = faces_(phi3, wet, dz, dx, 1:nx, 1:ny);
V = sum(~wet & reshape(zc, 1, 1, []) > -25, 'all') * dx * dy * 1;
% the model's discrete drag: the pressure of the wet cells beside the solid (its v-face momentum
% budget telescopes to that), so each solid run along y counts one cell more than its length
nr = sum(wet(:, 1:end - 1, :) & ~wet(:, 2:end, :), 'all');
fprintf('  2. staircase drag: F / (-c (V + runs dy dx dz)) = %.6f (expect 1); F / (-c V) = %.3f\n', ...
        Fs / (-cg * (V + nr * dy * dx)), Fs / (-cg * V));
F1 = faces_(ones(nx, ny, nz), wet, dz, dx, 1:nx, 1:ny);
fprintf('     closure with phi = 1: %.3g m^2 (expect 0)\n', F1);
% 3. a pressure field high upstream, low downstream of the bump gives a drag > 0
phi3 = repmat(-1e-3 * tanh((Y - 7.5e3) / 2e3), 1, 1, nz);
fprintf('  3. high upstream, low downstream: F = %.3g (expect > 0)\n', faces_(phi3, wet, dz, dx, 1:nx, 1:ny));
% 4. derivatives exact on a linear field, one-sided at edges
A = 2 * X + 3 * Y; Dx = ddim_(A, mask, dx, 1); Dy = ddim_(A, mask, dy, 2);
fprintf('  4. derivatives of a linear field: max errors %.1e %.1e (expect 0)\n', ...
        max(abs(Dx(mask) - 2), [], 'omitnan'), max(abs(Dy(mask) - 3), [], 'omitnan'));
% 5. geostrophic flow: u, v from phi; the momentum rebuild returns phi
f0 = 8.4168e-5; nz2 = 3; Kt = 1:nz2;
u3 = repmat(-Gy / f0, 1, 1, nz2); v3 = repmat(Gx / f0, 1, 1, nz2);
u3(~isfinite(u3)) = 0; v3(~isfinite(v3)) = 0;
zz = zeros(nx, ny, nz2); w3 = repmat(mask, 1, 1, nz2);
[p5, c5] = level_phi_(nz2, Kt, u3, v3, zz, zz, zz, zz, zz, w3, ones(nz2, 1), dx, dy, f0, true(nx, ny));
ok = isfinite(p5) & mask; e = p5(ok) - phi(ok); e = e - mean(e);
fprintf('  5. geostrophic rebuild: rms error / rms phi = %.2e, curl frac %.2e\n', sqrt(mean(e .^ 2)) / std(phi(ok)), c5);
end
