function pf_theory(varargin)
% pf_theory(...)   paper figures: model against theory, as Zhao et al.'s Fig.
%
% Three panels each, model (y) against theory (x), 1:1 line:
%   (a) sqrt(EKE) (cm/s): shelf mean, or the wake box with 'eke', 'wake'
%   (b) steered transport through the flank gate: model Q_s (the peak over X
%       of the offshore transport through x = X, y0 - b .. y0) against
%       Q_s,pred + Q_Ek,b (Ekman transport over the gate's length b), mSv
%   (c) shelf-break export Q_sb,off against Q_s,pred + Q_Ek + Q_eddy (mSv):
%       how much of the steered water leaves the shelf
% One figure per EKE theory (ps_theory):
%   pf_theory           steering APE: a prediction from the geometry
%   pf_theory_measured  the measured APE: tests Eq. 7 alone
%   pf_theory_eq8       Zhao's Eq. 8 APE from the initial profile
%   pf_theory_shear     shear (barotropic) scaling, EKE = C_sh v0^2 delta,
%                       delta = 1 + Z_s / H0 the obstacle's height fraction
%                       (1 for cape only); C_sh one constant fitted (log mean)
%                       to the unforced runs' EKE of the metric shown
% With 'eke', 'wake' the names end in _wake. The log has the transport budget
% and the energy table (C_BT, C_BC) from ps_theory.
% Shoal runs coloured by sweep (S.sweep_col), PS_R black, cape-only twins
% open gray. Each run once (PS_R and PS_cape sit in several sweeps).
% Options: as ps_config, and 'eps_v0' (true), 'ce' (1.1): see ps_theory;
% 'eke' ('shelf' or 'wake').

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'eps_v0', true); addParameter(ip, 'ce', 1.1); addParameter(ip, 'eke', 'shelf');
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
T = ps_theory(c, 'eps_v0', o.eps_v0, 'ce', o.ce);
u = T.Properties.UserData;
if strcmp(o.eke, 'wake'), em = T.eke_wake; sfx = '_wake'; elab = 'wake box'; else, em = T.eke; sfx = ''; elab = 'shelf mean'; end

% shear scaling: one constant over the unforced runs
g = T.v0 .^ 2 .* T.delta;
unf = T.tau == 0 & em > 0 & g > 0;
Csh = exp(mean(log(em(unf) ./ g(unf)), 'omitnan'));
T.eke_shear = Csh * g;
T.Qeddy_shear = o.ce * u.f * u.Lbox * T.Ld0 .* T.eke_shear ./ T.gp0 / 1e3;
fprintf('pf_theory: EKE %s; shear scaling C_sh = %.3g (EKE = C_sh v0^2 delta, fitted on %d unforced runs)\n', ...
        elab, Csh, nnz(unf));

V = {'steer', 'pf_theory', 'steering APE'; 'meas', 'pf_theory_measured', 'measured APE'; ...
     'eq8', 'pf_theory_eq8', 'Eq. 8 APE'; 'shear', 'pf_theory_shear', 'shear scaling'};
Em = 100 * sqrt(em);
for v = 1:size(V, 1)
    k = V{v, 1};
    et = 100 * sqrt(T.(['eke_' k]));
    qs = T.Qs_pred + T.QEk_b;
    qt = T.Qs_pred + T.QEk + T.(['Qeddy_' k]);
    f = figure('Color', 'w', 'Position', [40 40 1850 600], 'Visible', 'off');
    tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    panel_(nexttile(tl), T, et, Em, S, c, '\surd EKE, theory (cm s^{-1})', '\surd EKE, model (cm s^{-1})', ['EKE, ' elab], true);
    panel_(nexttile(tl), T, qs, T.Qs, S, c, 'Q_{s,pred} + Q_{Ek,b} (mSv)', 'Q_s, model (mSv)', 'Flank gate', false);
    panel_(nexttile(tl), T, qt, T.Q, S, c, 'Q_{s,pred} + Q_{Ek} + Q_{eddy} (mSv)', 'Q_{sb,off}, model (mSv)', 'Shelf break', false);
    ps_save(f, c, [V{v, 2} sfx], S);
    fprintf('%s (%s): rms log10 error sqrt(EKE) %.2f, Q_s %.2f, Q_sb,off %.2f\n', [V{v, 2} sfx], V{v, 3}, ...
            rmsl_(et, Em), rmsl_(qs, T.Qs), rmsl_(qt, T.Q));
end
end

% ═════════════════════════════════════════════════════════════════════════
function panel_(ax, T, xt, ym, S, c, xl, yl, ttl, leg)
xt = xt(:); ym = ym(:);
hold(ax, 'on');
mk = struct('Zs', 'o', 'Ls', 'd', 'v0', 's', 'z0', '^', 'tau', 'v', 'Zsh', 'p');
names = struct(); for s = c.sweeps, names.(s.key) = s.name; end
hl = gobjects(0); nm = {};
for key = fieldnames(mk)'
    sel = strcmp(T.sweep, key{1}) & ~T.cape_only & ~strcmp(T.run, c.ref);
    if ~any(sel), continue; end
    cc = S.sweep_col.(key{1});
    hl(end + 1) = plot(ax, xt(sel), ym(sel), mk.(key{1}), 'Color', cc, 'MarkerFaceColor', cc, 'MarkerSize', S.ms + 2); %#ok<AGROW>
    nm{end + 1} = names.(key{1}); %#ok<AGROW>
end
sel = strcmp(T.run, c.ref);
if any(sel), hl(end + 1) = plot(ax, xt(sel), ym(sel), 'p', 'Color', 'k', 'MarkerFaceColor', 'k', 'MarkerSize', S.ms + 8); nm{end + 1} = 'reference'; end
sel = T.cape_only;
if any(sel), hl(end + 1) = plot(ax, xt(sel), ym(sel), 'o', 'Color', S.cape, 'MarkerFaceColor', 'w', 'LineWidth', 1.4, 'MarkerSize', S.ms + 2); nm{end + 1} = 'cape only'; end
a = [xt; ym]; a = a(isfinite(a));
m = max([a; 1e-6]) * 1.1;
hl(end + 1) = plot(ax, [0 m], [0 m], 'k--', 'LineWidth', 1.4); nm{end + 1} = '1:1';
xlim(ax, [0 m]); ylim(ax, [0 m]); axis(ax, 'square');
ps_axes(ax, S, 'xlabel', xl, 'ylabel', yl, 'title', ttl);
grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
if leg, legend(ax, hl, nm, 'Location', 'northwest', 'FontSize', S.fs_small); end
end

function e = rmsl_(t, m)
ok = isfinite(t) & isfinite(m) & t > 0 & m > 0;
e = sqrt(mean(log10(t(ok) ./ m(ok)) .^ 2));
end
