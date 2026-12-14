function pf_theory(varargin)
% pf_theory(...)   paper figures: model against theory, as Zhao et al.'s Fig.
%
% Two panels each, model (y) against theory (x), 1:1 line:
%   (a) sqrt(EKE), shelf mean (cm/s)
%   (b) offshore export through the shelf break, Q_sb,off (mSv), against
%       Q_s,pred + Q_Ek + Q_eddy
% One figure per EKE theory (ps_theory):
%   pf_theory           steering APE: a prediction from the geometry
%   pf_theory_measured  the measured APE: tests Eq. 7 alone
%   pf_theory_eq8       Zhao's Eq. 8 APE from the initial profile
% Shoal runs coloured by sweep (S.sweep_col), PS_R black, cape-only twins
% open gray. Each run once (PS_R and PS_cape sit in several sweeps).
% Options: as ps_config, and 'eps_v0' (true), 'ce' (1.1): see ps_theory.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'eps_v0', true); addParameter(ip, 'ce', 1.1); parse(ip, varargin{:});
c = ps_config(varargin{:}); S = ps_style();
T = ps_theory(c, 'eps_v0', ip.Results.eps_v0, 'ce', ip.Results.ce);
% every numeric column must be one value per run: report and cut any that is not
for vn = T.Properties.VariableNames
    a = T.(vn{1});
    if isnumeric(a) && size(a, 2) ~= 1
        fprintf('pf_theory: WARNING column %s is %d x %d, using its first column\n', vn{1}, size(a, 1), size(a, 2));
        disp(a);
        T.(vn{1}) = a(:, 1);
    end
end
V = {'steer', 'pf_theory', 'steering APE'; 'meas', 'pf_theory_measured', 'measured APE'; 'eq8', 'pf_theory_eq8', 'Eq. 8 APE'};
for v = 1:size(V, 1)
    k = V{v, 1};
    et = 100 * sqrt(T.(['eke_' k])); em = 100 * sqrt(T.eke);
    qt = T.Qs_pred + T.QEk + T.(['Qeddy_' k]); qm = T.Q;
    f = figure('Color', 'w', 'Position', [40 40 1250 600], 'Visible', 'off');
    tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    panel_(nexttile(tl), T, et, em, S, c, '\surd EKE, theory (cm s^{-1})', '\surd EKE, model (cm s^{-1})', 'EKE', true);
    panel_(nexttile(tl), T, qt, qm, S, c, 'Q_{sb,off}, theory (mSv)', 'Q_{sb,off}, model (mSv)', 'Offshore transport', false);
    ps_save(f, c, V{v, 2}, S);
    fprintf('%s (%s): rms log10 error sqrt(EKE) %.2f, Q %.2f\n', V{v, 2}, V{v, 3}, rmsl_(et, em), rmsl_(qt, qm));
end
end

% ═════════════════════════════════════════════════════════════════════════
function panel_(ax, T, xt, ym, S, c, xl, yl, ttl, leg)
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
a = [xt(:); ym(:)]; a = a(isfinite(a));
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
