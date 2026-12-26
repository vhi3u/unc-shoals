function pf_streamfunction(varargin)
% pf_streamfunction(...)   paper figure: the reference run's time-mean circulation
%
% Over c.span (default here days 50-100: the reference run goes to day 100, so
% 50 days after the ~50-day spin-up in place of the suite's 30, for a steadier
% overturning; a 'span' given, as by PF_SPAN, overrides it):
%   (a-c) recirculation, the depth-integrated streamfunction
%         psi(x, y) = int_0^x V dx'  (mSv; psi = 0 at the coast), for PS_R,
%         its cape-only twin PS_cape, and their difference (the shoal's
%         part). Contours: streamlines of the depth-integrated flow; along the
%         coast psi < 0 is flow against v0 (a recirculation). Dashed: the
%         shelf-break export gate.
%   (d, e) overturning along the shoal axis y = y0,
%         Psi(x, z) = -int_{-H}^{z} (u - U/H) dz'  (m^2/s per metre of coast),
%         the cross-shelf exchange with the net transport removed (that part
%         is in psi), over the time-mean density sigma_0 (cmocean 'dense');
%         PS_R and PS_cape.
%         Solid: Psi > 0 (offshore above, onshore below); dashed: Psi < 0.
% Without a twin (the clusters after the PS_* sweeps): the reference alone, its
% recirculation and overturning side by side on panels of one size, titled
% Recirculation and Overturning (the span and contour steps go in the log);
% its overturning the meridional one of the whole shelf between the strips,
% Psi(x, z) = int_z^0 int u dy dz' (mSv; ps_fields' Psi_y) less each column's
% net transport (the domain is open in y; the net is in the recirculation), so
% 0 at the top and the bottom and its cells closed; about 7 contour levels inside the data's range (few,
% so the weak offshore cells stay clean), smoothed in x alone by a running mean
% over 'xsmooth' km (default 1; 0 for none), solid > 0 (clockwise:
% offshore above, onshore below), dashed < 0 (anticlockwise), no arrows (the
% caption gives the sense; 'arrows', true puts an arrowhead along the flow on
% each line, with 10 steps); over sigma_0 of the alongshore-mean T
% and S (sig_y; the bottom the deepest along y). The shoal crest (the y0 row's
% bottom) a solid red outline where it stands above the deepest bottom. The
% recirculation's colours span the data, white at 0.
% 'band', 'shoal': the overturning over the shoal band y0 +- 5 km alone
% instead (Psi_b, sig_b; the shoal in the bottom); writes
% pf_streamfunction_shoal.
% Options: as ps_config, 'band' ('shelf' | 'shoal'), 'arrows' (false) and
% 'xsmooth' (km, 1). Writes
% pf_streamfunction.png.

varargin = [{'span', [50 100]}, varargin];   % a later 'span' wins (inputParser keeps the last)
ip = inputParser; ip.KeepUnmatched = true; addParameter(ip, 'band', 'shelf'); addParameter(ip, 'arrows', false); addParameter(ip, 'xsmooth', 1); parse(ip, varargin{:});
c = ps_config(varargin{:}); S = ps_style();
twin = ~isempty(c.ref_cape);
A = ps_fields(c, c.ref);
if ~twin, single_(c, A, S, strcmp(ip.Results.band, 'shoal'), ip.Results.arrows, ip.Results.xsmooth); return; end
if twin
    B = ps_fields(c, c.ref_cape);
    f = figure('Color', 'w', 'Position', [40 40 1500 1250], 'Visible', 'off');
    tl = tiledlayout(f, 3, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
    P = {A.psi / 1e3, B.psi / 1e3, (A.psi - B.psi) / 1e3};
    ttl = {'PS\_R (cape + shoal)', 'PS\_cape (cape only)', 'shoal part: R - cape'};
    G = {A, B}; nm = {'PS\_R', 'PS\_cape'};
    mt = @(k) 1 + 2 * (k - 1); st = @(k) 13 + 3 * (k - 1); ms = [2 2]; ss = [1 3];
else
    f = figure('Color', 'w', 'Position', [40 40 700 1250], 'Visible', 'off');
    tl = tiledlayout(f, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    P = {A.psi / 1e3}; ttl = {'Reference'}; G = {A}; nm = {'Reference'};
    mt = @(k) 1; st = @(k) 5; ms = [2 2]; ss = [1 2];
end
iy = A.y >= c.strip * 1e3 & A.y <= A.r.Ly - c.strip * 1e3;
pm = max(abs(cell2mat(cellfun(@(p) p(:, iy), P(1:min(2, end)), 'UniformOutput', false)')), [], 'all', 'omitnan');
dm = max(abs(P{end}(:, iy)), [], 'all', 'omitnan');
for k = 1:numel(P)
    ax = nexttile(tl, mt(k), ms);
    m = pm; if k == 3, m = dm; end   % the difference on its own scale
    ps_map(ax, A, P{k}, S, 'cmap', S.balance, 'clim', [-m m], 'x_line', A.r.x_line / 1e3, ...
           'ylabels', k == 1, 'title', ttl{k}, 'strip', c.strip, 'isobaths', []);
    lv = nice_levels_(m, 20);
    x = A.x / 1e3; y = A.y(iy) / 1e3; Q = P{k}(:, iy)';
    contour(ax, x, y, Q, lv(lv > 0), 'k-', 'LineWidth', 0.6);
    contour(ax, x, y, Q, lv(lv < 0), 'k--', 'LineWidth', 0.6);
    contour(ax, x, y, Q, [0 0], 'k-', 'LineWidth', 1.3);
    cb = colorbar(ax, 'Location', 'southoutside'); cb.FontSize = S.fs_cb;
    cb.Label.String = sprintf('\\psi, days %g-%g (mSv)', c.span); cb.Label.FontSize = S.fs_cb;
end
Tc = cell2mat(cellfun(@(F) F.sig_ax(:), G(:), 'UniformOutput', false)); Tl = prctile(Tc(isfinite(Tc)), [1 99]);
Pm = max(abs(cell2mat(cellfun(@(F) F.Psi_ax(:), G(:), 'UniformOutput', false))), [], 'omitnan');
for k = 1:numel(G)
    F = G{k};
    ax = nexttile(tl, st(k), ss); hold(ax, 'on');
    x = F.x / 1e3; z = F.z;
    hp = pcolor(ax, x, z, F.sig_ax'); set(hp, 'EdgeColor', 'none');
    set(ax, 'Color', S.land); colormap(ax, S.dense); clim(ax, Tl);
    lv = nice_levels_(Pm, 16);
    if ~(Pm > 1e-6), lv = []; end
    if ~isempty(lv)
        contour(ax, x, z, F.Psi_ax', lv(lv > 0), 'k-', 'LineWidth', 0.8);
        contour(ax, x, z, F.Psi_ax', lv(lv < 0), 'k--', 'LineWidth', 0.8);
        stp = sprintf(' (contours every %.2g m^2 s^{-1})', lv(2) - lv(1));
    else, stp = ' (none)'; end
    xline(ax, F.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    xlim(ax, [F.r.cape_length / 1e3 - 2, max(65, F.r.x_line / 1e3 + 5)]); ylim(ax, [F.r.h_deep 0]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, 'z (m)', ''), ...
            'title', sprintf('%s: overturning on the shoal axis%s', nm{k}, stp));
    cb = colorbar(ax); cb.FontSize = S.fs_cb; cb.Label.String = '\sigma_0 (kg m^{-3})'; cb.Label.FontSize = S.fs_cb;
end
ps_save(f, c, 'pf_streamfunction', S);
end

function single_(c, A, S, shoal, arr, xsm)
% the reference alone: recirculation (a map) | overturning (near square),
% one height, colorbars to the right of each
% fixed panels (ps_layout): the recirculation exactly pf_reference_still's map
% panel (L0.map_w x L0.map_h px); the overturning as tall, shaped as that
% figure's x-z sections (247/271)
[~, ~, L0] = ps_layout(1, 1); close(gcf);
h = L0.map_h;
wr = L0.map_w; wo = round(h * L0.map_w / L0.xz_h);
[f, pos, L] = ps_layout([wr wo], h, 'gx', L0.cb_gap + L0.cb_w + 100 + 55, ...    % room for the bar's ticks and label, then z (m) and its ticks
                        'margin', [L0.left L0.bottom L0.cb_gap + L0.cb_w + 100 L0.top]);
iy = A.y >= c.strip * 1e3 & A.y <= A.r.Ly - c.strip * 1e3;
P = A.psi / 1e3;                                                    % mSv
m = max(abs(P(:, iy)), [], 'all', 'omitnan');
% the colour range of the data, white still at 0: balance cut to [pmin pmax] on the scale of m
pr = [min(P(:, iy), [], 'all', 'omitnan') max(P(:, iy), [], 'all', 'omitnan')];
cmr = interp1(linspace(-1, 1, size(S.balance, 1)), S.balance, linspace(pr(1), pr(2), 256) / m);
ax = axes(f, 'Position', pos(1, 1));
ps_map(ax, A, P, S, 'cmap', cmr, 'clim', pr, 'x_line', A.r.x_line / 1e3, ...
       'ylabels', true, 'title', 'Recirculation', 'strip', c.strip, 'isobaths', [], 'equal', false);
ax.Position = pos(1, 1);
lv = nice_levels_(m, 20);
x = A.x / 1e3; y = A.y(iy) / 1e3; Q = P(:, iy)';
contour(ax, x, y, Q, lv(lv > 0), 'k-', 'LineWidth', S.lw_cont);
contour(ax, x, y, Q, lv(lv < 0), 'k--', 'LineWidth', S.lw_cont);
contour(ax, x, y, Q, [0 0], 'k-', 'LineWidth', S.lw_cont);
ps_cbar(ax, L, S, '\psi (mSv)');
fprintf('pf_streamfunction: %s, days %g-%g; psi contours every %.3g mSv\n', A.label, c.span, lv(2) - lv(1));

ax = axes(f, 'Position', pos(1, 2)); hold(ax, 'on');
x = A.x / 1e3; z = A.z;
% all of it over the shelf between the strips: sigma_0 of the alongshore-mean T
% and S (ps_fields' sig_y; land only where every row is dry, so no shoal) and
% the meridional overturning Psi_y (mSv) less each column's net transport, so
% 0 at the top and the bottom and its contours closed; not smoothed
if shoal                                  % the shoal band y0 +- psi_band alone: its bottom the shoal's
    Sg = A.sig_b; Pz = A.Psi_b / 1e3; Wd = A.wet_b; ys = sprintf('y0 +- %g km', A.psi_band / 1e3); nm = 'pf_streamfunction_shoal';
else
    Sg = A.sig_y; Pz = A.Psi_y / 1e3; Wd = A.wet_y; ys = sprintf('y = %g-%g km', c.strip, A.r.Ly / 1e3 - c.strip); nm = 'pf_streamfunction';
end
hp = pcolor(ax, x, z, Sg'); set(hp, 'EdgeColor', 'none');
Tc = Sg(isfinite(Sg)); set(ax, 'Color', S.land); colormap(ax, S.dense); clim(ax, prctile(Tc, [1 99]));
shoal_(ax, x, z, A.dz, A.wet_ax, Wd);      % the shoal crest (the y0 row's bottom), a red outline
% less the net transport: Psi(z) - Q D(z) / h, D the wet depth from the surface
% to the cell's bottom face (Psi's own point), Q = Psi at the bottom
D = flip(cumsum(flip(Wd .* A.dz(:)', 2), 2), 2); hc = sum(Wd .* A.dz(:)', 2);
Pb = Pz; Pb(~Wd) = NaN; Q = arrayfun(@(i) lastwet_(Pb(i, :), Wd(i, :)), (1:size(Pz, 1))');
Pz = Pz - Q .* D ./ max(hc, eps); Pz(~Wd) = NaN;
% a running mean in x alone over xsm km (wet cells only; z untouched), for the
% grid-scale zigzags along the stepped slope; 0 for none
nw = max(1, round(xsm * 1e3 / median(diff(A.x))));
if nw > 1, Pz = movmean(Pz, nw, 1, 'omitnan'); Pz(~Wd) = NaN; end
Pm = max(abs(Pz(:)), [], 'omitnan');
if arr, lv = nice_levels_(Pm, 10); else, lv = count_levels_(Pz, 7); end
xline(ax, A.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
xlim(ax, [0 c.Xmax]); ylim(ax, [A.r.h_deep 0]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'z (m)', 'title', 'Overturning');
set(ax, 'Layer', 'top', 'Box', 'on'); ax.Position = pos(1, 2);
if Pm > 0
    contour(ax, x, z, Pz', lv(lv > 0), 'k-', 'LineWidth', S.lw_cont);
    contour(ax, x, z, Pz', lv(lv < 0), 'k--', 'LineWidth', S.lw_cont);
    if arr, arrows_(ax, x, z, Pz, lv); end
    fprintf(['pf_streamfunction: meridional overturning over %s, net transport removed per column; max |Psi| %.3g mSv, ' ...
             'contours every %.3g mSv (solid > 0: offshore above, onshore below; dashed < 0)%s; ' ...
             'x running mean over %g km (%d cells)\n'], ...
            ys, Pm, lv(2) - lv(1), ternary_(arr, ', arrows along the flow', ''), xsm * (nw > 1), nw);
end
ps_cbar(ax, L, S, '\sigma_0 (kg m^{-3})');
ps_save(f, c, nm, S);
end

function shoal_(ax, x, z, dz, wcrest, wdeep)
% the shoal on the axis row y0: its crest (the bottom of that row) as a solid red
% outline where it stands above the deepest bottom along y
zb = @(W) arrayfun(@(i) bot_(W(i, :), z, dz), 1:size(W, 1));
zc = zb(wcrest); zd = zb(wdeep);
if ~any(zc ~= zd), return; end
xe = [x(:)' - diff(x(1:2)) / 2, x(end) + diff(x(1:2)) / 2];       % cell edges
[xs, yc] = stairs(xe, [zc zc(end)]); [~, yd] = stairs(xe, [zd zd(end)]);
ye = yc; ye(abs(yc - yd) < 1e-9) = NaN;
plot(ax, xs, ye, '-', 'Color', [0.85 0.05 0.05], 'LineWidth', 2.6, 'HandleVisibility', 'off');
end

function q = lastwet_(p, w)
% Psi at the column's lowest wet cell: the net transport (0 on land)
k = find(w, 1); if isempty(k), q = 0; else, q = p(k); end
end

function arrows_(ax, x, z, P, lv)
% an arrowhead on each contour line longer than 60 px, staggered along the lines,
% pointing along the flow: u = -dPsi/dz, w = dPsi/dx (Psi integrated from the surface down)
xl = xlim(ax); zl = ylim(ax); pp = getpixelposition(ax);
sx = pp(3) / diff(xl); sz = pp(4) / diff(zl);                     % px per km, px per m
[Gx, Gz] = gradient(P', x * 1e3, z);                               % dPsi/dx, dPsi/dz on (z, x)
C = contourc(x, z, P', lv);
k = 1; j = 0;
while k < size(C, 2)
    n = C(2, k); xs = C(1, k + 1:k + n); zs = C(2, k + 1:k + n); k = k + n + 1;
    if n < 5, continue; end
    px = (xs - xl(1)) * sx; pz = (zs - zl(1)) * sz;
    s = [0 cumsum(hypot(diff(px), diff(pz)))];
    if s(end) < 60, continue; end
    fr = mod(0.5 + 0.382 * j, 1); j = j + 1;                     % staggered along the lines (golden ratio), not all at one side
    i = find(s >= fr * s(end), 1); i = min(max(i, 2), n - 1);
    t = [px(i + 1) - px(i - 1), pz(i + 1) - pz(i - 1)]; t = t / norm(t);
    u = -interp2(x, z, Gz, xs(i), zs(i)); w = interp2(x, z, Gx, xs(i), zs(i));
    if ~isfinite(u) || ~isfinite(w), continue; end
    tphys = [(xs(i + 1) - xs(i - 1)) * 1e3, zs(i + 1) - zs(i - 1)];
    if tphys * [u; w] < 0, t = -t; end
    nrm = [-t(2) t(1)]; c0 = [px(i) pz(i)];
    tri = [c0 + 9 * t; c0 - 7 * t + 6 * nrm; c0 - 3 * t; c0 - 7 * t - 6 * nrm];   % notched: tip, barb, notch, barb
    patch(ax, tri(:, 1) / sx + xl(1), tri(:, 2) / sz + zl(1), 'k', 'EdgeColor', 'none', 'HandleVisibility', 'off');
end
end

function b = bot_(w, z, dz)
% the bottom face of the lowest wet cell (z ascending); 0 on land
k = find(w, 1);
if isempty(k), b = 0; else, b = z(k) - dz(k) / 2; end
end

function lv = count_levels_(P, n)
% about n contour levels inside the data's range (0 left out): the step from
% 1, 2, 2.5, 5 x 10^k whose count of levels in [min max] is nearest n
v = P(isfinite(P)); if isempty(v) || ~any(v), lv = [-1 1]; return; end
lo = min(v); hi = max(v); e = 10 .^ (floor(log10((hi - lo) / n)) + (-1:1));
st = reshape([1; 2; 2.5; 5] * e, 1, []);
cnt = arrayfun(@(d) numel(setdiff(ceil(lo / d):floor(hi / d), 0)), st);
[~, i] = min(abs(cnt - n)); d = st(i);
lv = setdiff(ceil(lo / d):floor(hi / d), 0) * d;
end

function lv = nice_levels_(m, n)
if ~(m > 0), lv = [-1 1]; return; end
st = m / n; e = 10 ^ floor(log10(st)); nice = [1 2 5 10]; st = e * nice(find(st / e <= nice, 1));
lv = (-ceil(m / st):ceil(m / st)) * st; lv(lv == 0) = [];
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
