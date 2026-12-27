function pf_reference_still(varargin)
% pf_reference_still(...)   paper figure: a daily snapshot of the reference run PS_R
%
% The layout of vishoals_still's full panel, drawn here at the paper fonts
% (S.fs) so the colorbars sit where they should whatever the size:
%   top (2 rows): the surface, x <= Xmax, between the strips
%   bottom:       the x-z transect of the midy slice (its y dashed on the maps)
%   columns:      T, S, u, v, Ro = zeta / f, KE
% SI units throughout (m s^-1, m^2 s^-2), in the column titles: T (°C), S (psu),
% u, v (m s^-1), Local Rossby, KE (m^2 s^-2). Colorbars inside each panel, on a
% white backing, no units on them: the surface ones in the top-right corner, the
% transect ones in the bottom-left (over the land under the shoal). Colour limits from this snapshot
% (T, S padded min-max; u, v symmetric at the 99.5th percentile of |.|;
% Ro [-1 1]; KE 0 to the 99.5th percentile), surface and transect separately.
% Isopycnals sigma_0 (S practical, T in situ, TEOS-10 as vishoals_still; a
% linear EOS without GSW), 1.5 pt on every panel, labelled on the transects only, at 'rho_levels', or by default
% at most ~7 across the transect's range, at a step of 0.25, 0.5 or 1 kg/m^3.
% Options: as ps_config, and
%   'run'        default PS_R
%   'day'        default Inf: the last snapshot; else the nearest
%   'rho_levels' sigma_0 contour levels (kg/m^3), [] = automatic
%   'ftop', 'fmidy'  slice files, in place of the run's (for tests)
% Writes pf_reference_still.png/.pdf (pf_reference_still_<run> for another run).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'run', ''); addParameter(ip, 'day', Inf); addParameter(ip, 'rho_levels', []);
addParameter(ip, 'ftop', ''); addParameter(ip, 'fmidy', '');
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
lab = o.run; if isempty(lab), lab = c.ref; end
if isinf(o.day) && ~c.legacy, o.day = c.span(2); end   % the day the sweep runs end, not the 100-day reference's
ft = o.ftop; fy = o.fmidy;
if isempty(ft) || isempty(fy)
    r = ps_run(c, lab); ft = r.ftop; fy = r.fmidy;
    if isempty(ft) || isempty(fy), error('pf_reference_still: no top_/midy_ slices for %s', lab); end
end

% ---- the snapshot ----
x = rd_(ft, {'xC', 'x_caa', 'xc'}) / 1e3; y = rd_(ft, {'yC', 'y_aca', 'yc'}) / 1e3;
xz = rd_(fy, {'xC', 'x_caa', 'xc'}) / 1e3; z = rd_(fy, {'zC', 'z_aac', 'zc'});
ym = rd_(fy, {'yC', 'y_aca', 'yc'}) / 1e3;
tt = ncread(ft, 'time'); td = (tt - tt(1)) / 86400;
if isinf(o.day), it = numel(td); else, [~, it] = min(abs(td - o.day)); end
ix = find(x <= c.Xmax); iy = find(y >= c.strip & y <= y(end) - c.strip); jx = find(xz <= c.Xmax);
x = x(ix); y = y(iy); xz = xz(jx);
top = @(v) double(squeeze(ncread(ft, v, [ix(1) iy(1) 1 it], [numel(ix) numel(iy) 1 1])))';   % ny x nx
mid = @(v) double(squeeze(ncread(fy, v, [jx(1) 1 1 it], [numel(jx) 1 Inf 1])))';             % nz x nx
names = {'T', 'S', 'u_c', 'v_c', 'Ro', 'KE'};
A = cell(2, 6);
for k = 1:6, A{1, k} = top(names{k}); A{2, k} = mid(names{k}); end
for q = 1:2
    land = A{q, 1} == 0 | ~isfinite(A{q, 1});
    for k = 1:6, A{q, k}(land) = NaN; end
end
sig = {sigma0_(A{1, 2}, A{1, 1}, 0 * A{1, 1}), sigma0_(A{2, 2}, A{2, 1}, repmat(z(:), 1, numel(xz)))};
lv = o.rho_levels; if isempty(lv), lv = rho_levels_(sig{2}); end

% ---- layout: vishoals' full panel scaled to the paper fonts ----
fw = S.fig_w; fh = round(fw * 760 / 1350);                 % S.fig_w wide, vishoals' shape (was 1350 x 760 x 18/14)
f = figure('Color', 'w', 'Position', [40 40 fw fh], 'Visible', 'off');
tl = tiledlayout(f, 3, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
% the units in the titles (none above the bars, where they ran into the ticks);
% short names, so six fit across S.fig_w
ttl = {'T (°C)', 'S (psu)', 'u (m s^{-1})', 'v (m s^{-1})', 'Local Rossby', 'KE (m^2 s^{-2})'};
cmap = {S.thermal, S.haline, S.balance, S.balance, S.balance, S.ke_w};   % KE: swtth, white at 0
ax = gobjects(2, 6); cl = cell(2, 6);
for k = 1:6
    for q = 1:2
        cl{q, k} = lims_(A{q, k}, k);
        if q == 1
            ax(q, k) = nexttile(tl, k, [2 1]);
            hp = pcolor(ax(q, k), x, y, A{q, k}); hold(ax(q, k), 'on');
            [C, h] = contour(ax(q, k), x, y, sig{1}, lv, 'Color', [0.1 0.1 0.1], 'LineWidth', S.lw_iso);
            if ~isempty(C), clabel(C, h, 'FontSize', 12, 'LabelSpacing', 600); end   % 12 pt: the maps are narrow
            yline(ax(q, k), ym, '--', 'Color', S.gate, 'LineWidth', 1);
            ylim(ax(q, k), [y(1) y(end)]);
            ps_axes(ax(q, k), S, 'ylabel', ternary_(k == 1, 'y (km)', ''), 'title', ttl{k});
            set(ax(q, k), 'XTickLabel', []);
        else
            ax(q, k) = nexttile(tl, 12 + k);
            hp = pcolor(ax(q, k), xz, z, A{q, k}); hold(ax(q, k), 'on');
            [C, h] = contour(ax(q, k), xz, z, sig{2}, lv, 'Color', [0.1 0.1 0.1], 'LineWidth', S.lw_iso);
            if ~isempty(C), clabel(C, h, 'FontSize', 12, 'LabelSpacing', 600); end
            ylim(ax(q, k), [min(z) - 0.5, 0]);
            ps_axes(ax(q, k), S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, 'z (m)', ''));
        end
        set(hp, 'EdgeColor', 'none', 'FaceColor', 'interp'); set(ax(q, k), 'Color', S.land, 'Layer', 'top');
        colormap(ax(q, k), cmap{k}); clim(ax(q, k), cl{q, k});
        xlim(ax(q, k), [0 c.Xmax]);
        if k > 1, set(ax(q, k), 'YTickLabel', []); end
    end
end
drawnow;

% ---- colorbars: made first, then put from the settled axes positions ----
cb = gobjects(2, 6);
for k = 1:6
    for q = 1:2
        cb(q, k) = colorbar(ax(q, k));
        cbstyle_(cb(q, k), S, '', cl{q, k}, k);
    end
end
drawnow;
cw = 0.011 * 1350 * (S.fs / 14) * 1.3 / fw;          % bar width, figure units (~25 px, as before the figure was S.fig_w wide)
for pass = 1:2      % twice: MATLAB moves the last column's bars after the first placing
for k = 1:6
    % surface: inside the top-right corner; ticks and units to the left
    P = ax(1, k).Position; h = P(4) * 0.22;
    cb(1, k).Position = [P(1) + P(3) - cw - 0.05 * P(3), P(2) + P(4) - h - 0.08 * P(4), cw, h];
    cb(1, k).YAxisLocation = 'left';
    % transect: inside the bottom-left corner (over the land under the
    % shoal); ticks and units to the right
    P = ax(2, k).Position; h = P(4) * 0.5;
    cb(2, k).Position = [P(1) + 0.05 * P(3), P(2) + 0.08 * P(4), cw, h];
    cb(2, k).YAxisLocation = 'right';
end
drawnow;
end
fprintf('pf_reference_still: %s, day %.1f; isopycnals every %.2g kg/m^3\n', lab, td(it), median(diff(lv)));
name = 'pf_reference_still'; if ~strcmp(lab, c.ref), name = [name '_' lab]; end
ps_save(f, c, name, S);
end

% ═════════════════════════════════════════════════════════════════════════
function v = rd_(f, names)
for k = 1:numel(names)
    try, v = double(ncread(f, names{k})); v = v(:); return; catch, end
end
error('pf_reference_still: none of %s in %s', strjoin(names, ', '), f);
end

function s = sigma0_(SP, t, z)
if exist('gsw_sigma0', 'file')
    lat = 35.248; p = gsw_p_from_z(z, lat);
    SA = gsw_SA_from_SP(SP, p, 0, lat); s = gsw_sigma0(SA, gsw_CT_from_t(SA, t, p));
else
    s = 1027 * (1 - 1.7e-4 * (t - 10) + 7.6e-4 * (SP - 35)) - 1000;
end
end

function lv = rho_levels_(s)
s = s(isfinite(s)); if isempty(s), lv = []; return; end
lo = prctile(s, 1); hi = prctile(s, 99);
for st = [0.1 0.2 0.25 0.5 1 2]
    if (hi - lo) / st <= 7, break; end
end
lv = (ceil(lo / st):floor(hi / st)) * st;
end

function l = lims_(a, k)
a = a(isfinite(a));
if isempty(a), l = [0 1]; return; end
switch k
    case {1, 2}, l = [min(a) max(a)]; d = max(diff(l), 1e-3); l = l + [-0.02 0.02] * d;
    case {3, 4}, m = prctile(abs(a), 99.5); l = [-m m];
    case 5, l = [-1 1];
    case 6, l = [0 prctile(a, 99.5)];
end
if diff(l) <= 0, l = l + [-1 1] * max(abs(l(1)), 1) * 1e-3; end
end

function cbstyle_(cb, S, ttl, l, k)
cb.FontSize = S.fs_small; cb.Title.String = ttl; cb.Title.FontSize = S.fs_small;   % ttl '': the units are in the panel titles
d = diff(l); e = 10 ^ floor(log10(d / 2)); r = @(v) round(v / e) * e;
% two ticks, the ends (signed fields +-m, white at 0 between)
if any(k == [3 4 5]), m = floor(l(2) / e + 1e-9) * e; t = [-m m];     % Ro [-1 1]: m = 1, not 0
else, t = unique([r(l(1) + 0.05 * d), r(l(2) - 0.05 * d)]); end
t = unique(t(t >= l(1) - 1e-12 & t <= l(2) + 1e-12));
if numel(t) >= 2, cb.Ticks = t; end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
