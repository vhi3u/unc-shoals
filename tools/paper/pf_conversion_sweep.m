function pf_conversion_sweep(varargin)
% pf_conversion_sweep(...)   where the baroclinic and barotropic conversions feed the eddies, across the sweeps
%
% pf_conversion_overlap's plan view ('2d') for twelve runs, 2 rows x 6 maps,
% spaced as pf_reference_still's top panels (14 px apart):
%   top     Z_S sweep (three runs), then the L_S sweep
%   bottom  v0 sweep, then no wind, upwelling and downwelling (|tau| nearest 'tau')
% Each map: the depth-integrated conversions to EKE (ps_energy_maps, per unit
% density, m^3 s^-3), time means over c.span, coloured two ways on the bottom:
%   red     C_BC (baroclinic, <w'b'>) feeds the eddies
%   blue    C_BT (barotropic, shear production)
%   purple  both, in the same place
%   white   neither; land in sand
% Only the parts > 0 are coloured, all twelve maps on ONE scale t, the 'pct'
% (99th) percentile of the positive values of either over the ten no-wind runs
% (the upwelling run, much stronger, saturates); a colour's strength is
% min(C / t, 1). Both fields smoothed over 'smooth' cells (Hann, 8: 2 km) for the
% picture only. Black: the 'iso' (20 m) isobath, outlining the shoal; dashed: the
% shelf-break gate; x from 0 to 'xmax' (65 km). v0 titles without units (the
% caption). The key, right of the maps, gives the colour of every pair. The log
% has each run's shelf means and the shares of the shelf where each is above
% 'level' x t (0.25) alone and where both are.
% 'view', 'ratio': instead, C_BC / C_BT on a log scale ('rlim', 0.1 to 10;
% balance, red where C_BC is larger, blue where C_BT is), only where both are
% > 0 and their sum > 'mask' x t (0.1; the ratio of two small numbers is noise),
% each colour faded toward light gray by the strength min((C_BC + C_BT) / t, 1),
% the rest of the water light gray; one colorbar; written as pf_conversion_sweep_ratio.
% Options: as ps_config, 'pct', 'level', 'smooth', 'tau' (N/m^2, 0.02), 'xmax',
% 'iso', 'view' ('overlap', 'ratio'), 'mask', 'rlim'.
% Writes pf_conversion_sweep.png (extra/: not a paper figure).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'pct', 99); addParameter(ip, 'level', 0.25); addParameter(ip, 'smooth', 8); addParameter(ip, 'tau', 0.02);
addParameter(ip, 'xmax', 65); addParameter(ip, 'iso', 20);
addParameter(ip, 'view', 'overlap'); addParameter(ip, 'mask', 0.1); addParameter(ip, 'rlim', [0.1 10]);
parse(ip, varargin{:}); o = ip.Results; rat = strcmp(o.view, 'ratio');
c = ps_config(varargin{:}); S = ps_style();

% the twelve runs, with their titles
labs = cell(2, 6); ttl = repmat({''}, 2, 6);
labs(1, 1:3) = sweep_(c, 'Zs'); labs(1, 4:6) = sweep_(c, 'Ls'); labs(2, 1:3) = sweep_(c, 'v0');
labs(2, 4:6) = wind_(c, o.tau); ttl(2, 4:6) = {'No wind', 'Upwelling', 'Downwelling'};
key = {'Zs', 'Zs', 'Zs', 'Ls', 'Ls', 'Ls'; 'v0', 'v0', 'v0', '', '', ''};   % titles from the run's value

% the conversions, smoothed, and one scale over all of them
D = cell(2, 6); v = [];
for k = 1:numel(labs)
    if isempty(labs{k}), continue; end
    try, M = ps_energy_maps(c, labs{k});
    catch err, fprintf('pf_conversion_sweep: %s skipped (%s)\n', labs{k}, err.message); continue; end
    if strcmp(key{k}, 'v0'), ttl{k} = sprintf('v_0 = %g', M.r.v0);        % units in the caption: the panels are narrow
    elseif ~isempty(key{k}), [~, ttl{k}] = ps_value(M.r, key{k}); end
    x = M.x / 1e3; y = M.y / 1e3;
    ix = x <= c.Xmax; iy = y >= c.strip & y <= max(y) - c.strip;
    d.x = x(ix); d.y = y(iy); d.H = M.h(ix, iy); d.xg = M.r.x_line / 1e3;
    d.BC = M.CBC(ix, iy) / c.rho0; d.BT = M.CBT(ix, iy) / c.rho0;     % m^3 s^-3
    d.wet = d.H > 0 & isfinite(d.BC) & isfinite(d.BT);
    d.BCs = smooth_(d.BC, o.smooth); d.BTs = smooth_(d.BT, o.smooth);
    if ~(k == 10 || k == 12)                                       % the scale from the no-wind runs: the wind runs (bottom right) may saturate
        v = [v; d.BCs(d.wet & d.BCs > 0); d.BTs(d.wet & d.BTs > 0)]; %#ok<AGROW>
    end
    D{k} = d;
end
if isempty(v), error('pf_conversion_sweep: none of the runs could be read'); end
t = max(prctile(v, o.pct), eps);
red = [0.78 0.06 0.06]; blue = [0.06 0.22 0.82];

% layout: pf_reference_still's spacing (14 px gaps, 70 px left margin), the key on the right
[~, ~, L0] = ps_layout(1, 1); close(gcf);
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, 6), [L0.map_h L0.map_h], 'gx', 14, 'gy', 48, ...
                        'margin', [70 L0.bottom 175 L0.top]);
fprintf(['pf_conversion_sweep: days %g-%g; one scale t = %.3g m^3/s^3 (%g%% of the positive values of the no-wind runs); ' ...
         'smoothed over %d cells; shares at %.2g t\n'], c.span, t, o.pct, o.smooth, o.level);
for i = 1:2
    for j = 1:6
        ax = axes(f, 'Position', pos(i, j)); d = D{i, j};
        if isempty(d), axis(ax, 'off'); continue; end
        hold(ax, 'on');
        a = min(max(d.BCs, 0) / t, 1); b = min(max(d.BTs, 0) / t, 1); a(~d.wet) = 0; b(~d.wet) = 0;
        if rat, Cimg = ratio_(d, t, o, S); else, Cimg = rgb_(d.H, a, b, red, blue, S); end
        image(ax, d.x, d.y, permute(Cimg, [2 1 3]));
        set(ax, 'YDir', 'normal');
        Hc = d.H; Hc(Hc <= 0) = NaN;                               % the shoal (and the coast): one thin isobath
        contour(ax, d.x, d.y, Hc', [o.iso o.iso], 'k-', 'LineWidth', 0.8);
        xline(ax, d.xg, '--', 'Color', S.gate, 'LineWidth', 1.2);
        xlim(ax, [0 o.xmax]); ylim(ax, [d.y(1) d.y(end)]);
        ps_axes(ax, S, 'xlabel', ternary_(i == 2, 'x (km)', ''), 'ylabel', ternary_(j == 1, 'y (km)', ''), 'title', ttl{i, j});
        set(ax, 'XTick', [0 30 60]);
        if i == 1, set(ax, 'XTickLabel', []); end
        if j > 1, set(ax, 'YTickLabel', []); end
        ax.Position = pos(i, j);
        report_(labs{i, j}, d, a, b, o.level);
    end
end
P = pos(1, 6) .* [L.fw L.fh L.fw L.fh];                          % the key: right of the top row's last map
if rat                                                           % a colorbar beside both rows
    P2 = pos(2, 6) .* [L.fw L.fh L.fw L.fh]; h = 0.7 * (P(2) + P(4) - P2(2));
    k = axes(f, 'Position', L.px(P(1) + P(3), P2(2), 1, 1), 'Visible', 'off');
    colormap(k, S.balance); clim(k, log10(o.rlim));
    cb = colorbar(k, 'Position', L.px(P(1) + P(3) + 30, P2(2) + (P(2) + P(4) - P2(2) - h) / 2, L.cb_w, h));
    tk = ceil(log10(o.rlim(1))):floor(log10(o.rlim(2)));
    cb.Ticks = tk; cb.TickLabels = compose('%g', 10 .^ tk); cb.FontSize = S.fs;
    cb.Label.String = 'C_{BC} / C_{BT}'; cb.Label.FontSize = S.fs;
else
    kw = 95; key_(f, S, red, blue, t, L.px(P(1) + P(3) + 60, P(2) + P(4) - kw - 40, kw, kw));
end
ps_save(f, c, ['pf_conversion_sweep' ternary_(rat, '_ratio', '')], S);
end

% ═════════════════════════════════════════════════════════════════════════
function L = sweep_(c, key)
% the runs of one sweep, by value (the first three)
L = {'', '', ''};
w = c.sweeps(strcmp({c.sweeps.key}, key)); if isempty(w), return; end
n = min(3, numel(w.labels)); L(1:n) = w.labels(1:n);
end

function L = wind_(c, t)
% no wind (the reference), then the upwelling (tau > 0) and the downwelling run nearest |tau| = t
L = {c.ref, '', ''};
w = c.sweeps(strcmp({c.sweeps.key}, 'tau')); if isempty(w) || ~isfile(c.toml), return; end
T = read_sweep_table(c.toml); lab = {T.run_label}; tau = zeros(1, numel(w.labels));
for k = 1:numel(w.labels)
    r = T(find(strcmp(lab, w.labels{k}), 1)); if isfield(r, 'wind_stress'), tau(k) = r.wind_stress; end
end
sg = [1 -1];
for m = 1:2
    i = find(sign(tau) == sg(m)); if isempty(i), continue; end
    [~, j] = min(abs(abs(tau(i)) - t)); L{m + 1} = w.labels{i(j)};
end
end

function C = ratio_(d, t, o, S)
% log10(C_BC / C_BT) on balance over o.rlim (red: C_BC larger, blue: C_BT), where
% both are > 0 and their sum > o.mask x t, faded toward light gray by the strength
% min((C_BC + C_BT) / t, 1); the rest of the water light gray, land in sand
ok = d.wet & d.BCs > 0 & d.BTs > 0 & (d.BCs + d.BTs) > o.mask * t;
R = zeros(size(d.BCs)); R(ok) = log10(d.BCs(ok) ./ d.BTs(ok)); lr = log10(o.rlim);   % real: only where both > 0
cm = S.balance; n = size(cm, 1);
i = round((min(max(R, lr(1)), lr(2)) - lr(1)) / diff(lr) * (n - 1)) + 1; i(~ok) = 1;
C = zeros([size(R) 3]);
g = 0.9; w = min(max(d.BCs + d.BTs, 0) / t, 1); w(~ok) = 0;     % light gray: no ratio, or weak
for j = 1:3
    Cj = (1 - w) * g + w .* reshape(cm(i, j), size(R)); Cj(d.H <= 0) = S.sand(j); C(:, :, j) = Cj;
end
end

function C = rgb_(H, a, b, red, blue, S)
% white, toward the mix of red and blue by the stronger one; land in sand
gr = 1;
C = zeros([size(H) 3]); m = max(a, b); s = a + b; s(s == 0) = 1;
for j = 1:3
    Cj = (1 - m) .* gr + m .* (a * red(j) + b * blue(j)) ./ s;
    Cj(H <= 0) = S.sand(j); C(:, :, j) = Cj;
end
end

function key_(f, S, red, blue, t, kp)
% the two-way colour key: C_BC across, C_BT up, each 0 .. t
n = 64; [A, B] = meshgrid(linspace(0, 1, n));
m = max(A, B); s = A + B; s(s == 0) = 1; K = zeros(n, n, 3);
for j = 1:3, K(:, :, j) = (1 - m) * 1 + m .* (A * red(j) + B * blue(j)) ./ s; end
k = axes(f, 'Position', kp);
image(k, [0 1], [0 1], K); set(k, 'YDir', 'normal');
e = floor(log10(t)); tm = t / 10 ^ e;
set(k, 'XTick', [0 1], 'YTick', [0 1], 'XTickLabel', {'0', sprintf('%.2g', tm)}, 'YTickLabel', {'0', sprintf('%.2g', tm)}, ...
       'FontSize', S.fs, 'TickDir', 'out', 'Box', 'on', 'LineWidth', S.lw_box);
xlabel(k, 'C_{BC}', 'FontSize', S.fs, 'FontWeight', 'bold'); ylabel(k, 'C_{BT}', 'FontSize', S.fs, 'FontWeight', 'bold');
title(k, {sprintf('10^{%d}', e), 'm^3 s^{-3}'}, 'FontSize', S.fs, 'FontWeight', 'normal');
end

function report_(lab, d, a, b, lev)
sh = (d.x(:) < d.xg) & d.wet; n = nnz(sh);
A = sh & a >= lev; B = sh & b >= lev;
fprintf('  %-34s shelf means C_BC %+.3g, C_BT %+.3g m^3/s^3; above the line: C_BC alone %.1f%%, C_BT alone %.1f%%, both %.1f%%\n', ...
        lab, mean(d.BC(sh)), mean(d.BT(sh)), 100 * nnz(A & ~B) / n, 100 * nnz(B & ~A) / n, 100 * nnz(A & B) / n);
end

function B = smooth_(A, n)
% running mean over n x n cells (Hann weights), NaN left out and kept
if n <= 1, B = A; return; end
w = sin(pi * (1:n)' / (n + 1)) .^ 2; K = w * w';
m = isfinite(A); A0 = A; A0(~m) = 0;
B = conv2(A0, K, 'same') ./ conv2(double(m), K, 'same'); B(~m) = NaN;
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
