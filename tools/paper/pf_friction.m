function pf_friction(varargin)
% pf_friction(...)   paper figure: what bottom friction does to the steering
%
% (a) Q_s against bottom roughness (free slip, z0 = 2.5e-4, 2.5e-3, 2.5e-2 m):
%     cape + shoal (black), cape only (gray dashed), and the shoal's own part
%     Q_s - Q_s,cape (S.shoal, squares).
% (b) The leak through the wall, Q_up(x_x) - Q_off(x_x) (water that crosses
%     the ridge inshore of the crossing point), shoal run minus its cape twin,
%     against the bottom Ekman transport the theory offers for it,
%     Psi_E L_S = C_d u_b^2 L_S / f, with u_b the diagnosed rms near-bottom
%     speed over the ridge's upstream flank and C_d = (kappa / ln(z1/z0))^2.
%     Every unforced shoal run with a twin, coloured by sweep (S.sweep_col); 1:1 line.
% (c) u_b and C_d against roughness: friction slows the bottom flow, so the
%     stress C_d u_b^2 grows less than C_d.
% (d) Shelf-mean EKE against roughness, shoal and cape only.
% Options: as ps_config. Writes pf_friction.png/.pdf.

c = ps_config(varargin{:}); S = ps_style();
z = c.sweeps(strcmp({c.sweeps.key}, 'z0'));
n = numel(z.labels);
A = cell(1, n); B = cell(1, n);
for k = 1:n, A{k} = try_(c, z.labels{k}); B{k} = try_(c, z.twins{k}); end
x = nan(1, n);
for k = 1:n
    q = A{k}; if isempty(q), q = B{k}; end
    if isempty(q), continue; end
    if q.r.free_slip, x(k) = NaN; else, x(k) = q.r.z0; end
end
fsx = min(x(isfinite(x)), [], 'omitnan') / 10; if isempty(fsx) || ~isfinite(fsx), fsx = 2.5e-5; end
x(isnan(x)) = fsx;
g = @(C, fld) cellfun(@(q) getq_(q, fld), C);

f = figure('Color', 'w', 'Position', [40 40 1800 470], 'Visible', 'off');
tl = tiledlayout(f, 1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
% (a)
ax = nexttile(tl); hold(ax, 'on');
qa = g(A, 'Qs'); qb = g(B, 'Qs');
plot(ax, x, qa, 'o-', 'Color', S.ref, 'MarkerFaceColor', S.ref, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'cape + shoal');
plot(ax, x, qb, 'o--', 'Color', S.cape, 'MarkerFaceColor', 'w', 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'cape only');
plot(ax, x, qa - qb, 's-', 'Color', S.shoal, 'MarkerFaceColor', S.shoal, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'shoal part');
rough_axis_(ax, x, fsx, S, 'Q_s (mSv)', 'steered transport');
legend(ax, 'Location', 'best', 'FontSize', S.fs_small, 'Box', 'off');
% (b) leak against Psi_E L_S, every unforced shoal run with a twin
ax = nexttile(tl); hold(ax, 'on');
keys = {'Zs', 'Ls', 'Zsh', 'v0', 'z0'}; mx = 0.1;
for kk = 1:numel(keys)
    s = c.sweeps(strcmp({c.sweeps.key}, keys{kk})); first = true;
    if isempty(s), continue; end                      % a sweep left out (Z_sh)
    for m = 1:numel(s.labels)
        if isempty(s.twins{m}), continue; end
        a = try_(c, s.labels{m}); b = try_(c, s.twins{m});
        if isempty(a) || isempty(b), continue; end
        pred = a.PsiE * a.r.Ls_km * 1e3 / 1e3;               % mSv
        meas = a.leak - b.leak;
        if first, hv = 'on'; else, hv = 'off'; end; first = false;
        cc = S.sweep_col.(keys{kk});
        plot(ax, pred, meas, 'o', 'Color', cc, 'MarkerFaceColor', cc, 'MarkerSize', S.ms, ...
             'DisplayName', s.name, 'HandleVisibility', hv);
        mx = max([mx, pred, meas]);
    end
end
plot(ax, [0 mx], [0 mx], '-', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
axis(ax, 'square');
ps_axes(ax, S, 'xlabel', 'C_d u_b^2 L_S / f (mSv)', 'ylabel', 'leak, shoal - cape (mSv)', 'title', 'leak against bottom Ekman');
legend(ax, 'Location', 'southeast', 'FontSize', S.fs_small, 'Box', 'off');
% (c)
ax = nexttile(tl); hold(ax, 'on');
yyaxis(ax, 'left');
plot(ax, x, 100 * g(A, 'ub'), 'o-', 'Color', S.ref, 'MarkerFaceColor', S.ref, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'u_b, cape + shoal');
plot(ax, x, 100 * g(B, 'ub'), 'o--', 'Color', S.cape, 'MarkerFaceColor', 'w', 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'u_b, cape only');
ylabel(ax, 'u_b (cm s^{-1})', 'FontSize', S.fs_lab, 'FontWeight', 'bold'); set(ax, 'YColor', 'k');
yyaxis(ax, 'right');
plot(ax, x, 1e3 * g(A, 'Cd'), 'd-', 'Color', S.col_Q, 'MarkerFaceColor', S.col_Q, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'C_d');
ylabel(ax, '10^3 C_d', 'FontSize', S.fs_lab, 'FontWeight', 'bold'); set(ax, 'YColor', S.col_Q);
yyaxis(ax, 'left');
rough_axis_(ax, x, fsx, S, '', 'near-bottom speed and drag');
legend(ax, 'Location', 'best', 'FontSize', S.fs_small, 'Box', 'off');
% (d)
ax = nexttile(tl); hold(ax, 'on');
plot(ax, x, 1e4 * g(A, 'eke_shelf'), 'o-', 'Color', S.ref, 'MarkerFaceColor', S.ref, 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'cape + shoal');
plot(ax, x, 1e4 * g(B, 'eke_shelf'), 'o--', 'Color', S.cape, 'MarkerFaceColor', 'w', 'LineWidth', S.lw, 'MarkerSize', S.ms, 'DisplayName', 'cape only');
set(ax, 'YScale', 'log');
rough_axis_(ax, x, fsx, S, 'shelf EKE (cm^2 s^{-2})', 'shelf EKE');
ps_save(f, c, 'pf_friction', S);
end

% ═════════════════════════════════════════════════════════════════════════
function v = getq_(q, fld)
if isempty(q), v = NaN; else, v = q.(fld); end
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_friction: %s skipped (%s)\n', label, err.message); end
end

function rough_axis_(ax, x, fsx, S, yl, ttl)
set(ax, 'XScale', 'log', 'XTickLabelRotation', 0);
t = unique([fsx, x(x > fsx)]);
set(ax, 'XTick', t, 'XTickLabel', [{'f.s.'}, arrayfun(@(q) sprintf('%g', q * 1e3), t(2:end), 'UniformOutput', false)]);
xlim(ax, [fsx / 2, max(x) * 2]);
ps_axes(ax, S, 'xlabel', 'z_0 (mm)', 'ylabel', yl, 'title', ttl);
grid(ax, 'on'); set(ax, 'GridAlpha', 0.12, 'XMinorGrid', 'off', 'XMinorTick', 'off');
end
