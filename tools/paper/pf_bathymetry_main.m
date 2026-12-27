function pf_bathymetry_main(varargin)
% pf_bathymetry_main(...)   the main bottom: against real Diamond Shoals (GEBCO), and its Z_S family
%
% The bottom of c.ref (ps_bottom/ps_zbot, no model output) against GEBCO 2026
% (smoothed 1 km, as capeprofile_vs_gebco.m) and, dashed, the reference of a
% second cluster ('vs', default shoal_ref: the old parametric shoal):
%   plan view     depth with isobaths, x <= c.Xmax, the strips shaded, the
%                 shelf-break gate dashed
%   along axis    from the cape tip (model; the coast when cape_length is 0)
%                 and from the cape point (real, along 132.5 deg)
%   across        8 km out, against the distance from the shoal's axis
%   shelf         away from the shoal (model y = Ly - strip; real 25 km N and
%                 W of the cape point)
%   Z_S family    c.ref along the axis with Z_S = 0, -5, -10, -15 m (the sweep) and
%                 no shoal (Z_S = Z_sh): the height above the shelf scaled, the
%                 length held (tip_depth moves with Z_S)
% The log also has the front's slope (-15 to -24 m) and the steepest slope.
% The log has the measured values (depths, where the axis passes -15 and
% -30 m, the crest and its flanks 8 km out).
% Needs the GEBCO files (in the repo root, not in git): run it where they are.
% Options: as ps_config, and
%   'vs'          a second cluster to draw ('' none; default shoal_ref, or ''
%                 for shoal_ref itself)
%   'file', 'file_south'   the GEBCO NetCDFs
% Writes pf_bathymetry_main.png/.pdf in plots/<cluster>.

c = ps_config(varargin{:}); S = ps_style();
ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'vs', 'default');
addParameter(ip, 'file', fullfile(c.repo, 'GEBCO_27_Nov_2026_00de4bdb7f16', 'gebco_2026_n36.0095_s35.007_w-76.0_e-75.0.nc'));
addParameter(ip, 'file_south', fullfile(c.repo, 'GEBCO_01_Dec_2026_a0dfba029c18', 'gebco_2026_n36.0_s32.0_w-79.0_e-74.0.nc'));
parse(ip, varargin{:}); o = ip.Results;
if strcmp(o.vs, 'default'), o.vs = 'shoal_ref'; if strcmp(c.cluster, 'shoal_ref'), o.vs = ''; end, end
if ~isfile(o.file), error('pf_bathymetry_main: no GEBCO file %s (not in git: run where it is)', o.file); end

% ── the model bottoms: km from the cape tip along the axis (s), across (n) ──
pR = ps_bottom(c, c.ref);
Mo = {struct('lab', strrep(c.ref, '_', '\_'), 'name', c.ref, 'p', pR, 'col', S.sweep_col.Zs, 'ls', '-')};
if ~isempty(o.vs)
    cv = c; cv.toml = fullfile(c.repo, 'src', 'sweep', ['params_' o.vs '.toml']);
    T = read_sweep_table(cv.toml); lv = T(1).run_label;
    Mo{2} = struct('lab', sprintf('%s (%s)', strrep(lv, '_', '\_'), strrep(o.vs, '_', '\_')), 'name', lv, ...
                    'p', ps_bottom(cv, lv), 'col', S.shoal, 'ls', '--');
end
zsn = @(p, s, n) ps_zbot(p, p.cape_length + s, p.y0 + n);

% ── the real bottom, km east/north of the cape point ─────────────────────
lon0 = -75.525078; lat0 = 35.221512; az = 132.5;
kx = 6371 * cosd(lat0) * pi / 180; ky = 6371 * pi / 180;
xe = -40:0.25:45; yn = -45:0.25:35;
[XE, YN] = meshgrid(xe, yn);
Zr = sample_(o.file, lon0 + XE / kx, lat0 + YN / ky, kx, ky);
if isfile(o.file_south)
    Z2 = sample_(o.file_south, lon0 + XE / kx, lat0 + YN / ky, kx, ky);
    Zr(isnan(Zr)) = Z2(isnan(Zr));
end
Zr(Zr > 0) = 0;
Fr = griddedInterpolant({yn, xe}, Zr);
es = [sind(az) cosd(az)]; en = [sind(az - 90) cosd(az - 90)];
real_sn = @(s, n) reshape(Fr(s(:) * es(2) + n(:) * en(2), s(:) * es(1) + n(:) * en(1)), size(s));

% ── measured values, for the log ─────────────────────────────────────────
sv = 0:0.05:70; nv = -30:0.05:30;
za = real_sn(sv, 0 * sv); zxa = real_sn(8 + 0 * nv, nv);
zm = cellfun(@(m) zsn(m.p, sv, 0 * sv), Mo, 'UniformOutput', false);
zxm = cellfun(@(m) zsn(m.p, 8 + 0 * nv, nv), Mo, 'UniformOutput', false);
at = @(z, v) first_(sv(sv > 1 & z < v));
fprintf('\npf_bathymetry_main: along the shoal axis (real from the cape point, models from the cape tip)\n');
hdr = [{'GEBCO'}, cellfun(@(m) m.name, Mo, 'UniformOutput', false)];
fprintf('  %-28s', ''); fprintf(' %12s', hdr{:}); fprintf('\n');
row_('depth at 3 km (m)', [interp1(sv, za, 3), cellfun(@(z) interp1(sv, z, 3), zm)]);
row_('depth at 10 km (m)', [interp1(sv, za, 10), cellfun(@(z) interp1(sv, z, 10), zm)]);
row_('axis through -15 m (km)', [at(za, -15), cellfun(@(z) at(z, -15), zm)]);
row_('axis through -30 m (km)', [at(za, -30), cellfun(@(z) at(z, -30), zm)]);
row_('crest 8 km out (m)', [max(zxa(abs(nv) < 3)), cellfun(@max, zxm)]);
row_('beside it, n = 15 km (m)', [mean(real_sn([8 8], [-15 15])), cellfun(@(m) zsn(m.p, 8, 15), Mo)]);
front = @(z) 9 / (at(z, -24) - at(z, -15));
row_('front, -15 to -24 m (m/km)', [front(za), cellfun(front, zm)]);
ms = @(z) max(-gradient(z(sv >= 5 & sv <= 30), 0.05));
row_('steepest, 5-30 km (m/km)', [ms(za), cellfun(ms, zm)]);

% ── figure ───────────────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [40 40 2000 1120], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
lg = @(ax) legend(ax, 'Location', 'southwest', 'FontSize', S.fs_small, 'Box', 'off');
gebco = {'k-', 'LineWidth', 2.4};

% plan view, as pf_plan_view
ax = nexttile(tl, 1, [2 1]); hold(ax, 'on');
x = 0:0.1:c.Xmax; y = 0:0.1:pR.Ly; [X, Y] = ndgrid(x, y);
D = -ps_zbot(pR, X, Y)'; D(D <= 0) = NaN;
hp = pcolor(ax, x, y, D); set(hp, 'EdgeColor', 'none', 'FaceColor', 'interp');
colormap(ax, S.deep); clim(ax, [0 -pR.h_deep]); set(ax, 'Color', S.sand);
[C, hc] = contour(ax, x, y, D, [5 10 15 20 25 30 40], 'Color', S.iso, 'LineWidth', 0.6);
clabel(C, hc, 'FontSize', S.fs_small - 2, 'LabelSpacing', 500, 'Color', S.iso);
for ys = [0 c.strip; pR.Ly - c.strip pR.Ly]'
    patch(ax, [0 c.Xmax c.Xmax 0], [ys(1) ys(1) ys(2) ys(2)], 'w', 'FaceAlpha', 0.55, 'EdgeColor', 'none');
end
plot(ax, pR.x_break * [1 1], [c.strip pR.Ly - c.strip], '--', 'Color', 'w', 'LineWidth', 1.6);
plot(ax, [pR.cape_length c.Xmax], pR.y0 * [1 1], ':', 'Color', 'k', 'LineWidth', 1.2);
axis(ax, 'equal'); xlim(ax, [0 c.Xmax]); ylim(ax, [0 pR.Ly]);
ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', 'y (km)', 'title', Mo{1}.lab);
cb = colorbar(ax, 'Location', 'southoutside'); cb.FontSize = S.fs_cb;
cb.Label.String = 'depth (m)'; cb.Label.FontSize = S.fs_cb;

% along the axis
ax = nexttile(tl, 2); hold(ax, 'on');
plot(ax, sv, za, gebco{:}, 'DisplayName', 'GEBCO');
for k = 1:numel(Mo), line_(ax, sv, zm{k}, Mo{k}, S); end
sec_(ax, S, 's along the shoal axis (km)', [0 45], 'along the axis'); lg(ax);

% across, 8 km out
ax = nexttile(tl, 3); hold(ax, 'on');
plot(ax, nv, zxa, gebco{:}, 'DisplayName', 'GEBCO');
for k = 1:numel(Mo), line_(ax, nv, zxm{k}, Mo{k}, S); end
sec_(ax, S, 'n across the axis (km)', [-30 30], 'across, 8 km out'); lg(ax);

% the shelf away from the shoal
ax = nexttile(tl, 5); hold(ax, 'on');
dv = 0:0.05:45;
[zN, dN] = coast_(@(d) Fr(25 + 0 * d, d), dv); [zW, dW] = coast_(@(d) Fr(-d, -25 + 0 * d), dv);
plot(ax, dN, zN, gebco{:}, 'DisplayName', 'GEBCO, 25 km N');
plot(ax, dW, zW, 'k:', 'LineWidth', 2.4, 'DisplayName', 'GEBCO, 25 km W');
for k = 1:numel(Mo)
    p = Mo{k}.p; line_(ax, dv, ps_zbot(p, dv, (p.Ly - c.strip) + 0 * dv), Mo{k}, S);
end
sec_(ax, S, 'distance from the coast (km)', [0 45], 'the shelf away from the shoal'); lg(ax);

% the Z_S family along the axis: the shoal's height above the shelf scaled
% from the reference (crest Z_S at the coast; tip Z_sh + (Z_S - Z_sh) (tip - Z_sh) / (Zs_ref - Z_sh)),
% length held, down to no shoal (Z_S = Z_sh)
ax = nexttile(tl, 6); hold(ax, 'on');
zsv = [0 -5 -10 -15 pR.Zsh]; col = S.seq(numel(zsv) - 1);
for k = 1:numel(zsv)
    p = zs_(pR, zsv(k));
    if k < numel(zsv)
        plot(ax, sv, zsn(p, sv, 0 * sv), '-', 'Color', col(k, :), 'LineWidth', S.lw, ...
             'DisplayName', sprintf('Z_S = %g m (tip %.0f m)', zsv(k), p.tip_depth));
    else
        plot(ax, sv, zsn(p, sv, 0 * sv), '--', 'Color', S.cape, 'LineWidth', S.lw, 'DisplayName', 'no shoal (Z_S = Z_{sh})');
    end
end
sec_(ax, S, 's along the shoal axis (km)', [0 30], [Mo{1}.lab ': Z_S']); lg(ax);

ps_save(f, c, 'pf_bathymetry_main', S);
end

% ═════════════════════════════════════════════════════════════════════════
function line_(ax, x, z, m, S)
plot(ax, x, z, m.ls, 'Color', m.col, 'LineWidth', S.lw + 0.4, 'DisplayName', m.lab);
end

function sec_(ax, S, xl, xlm, ttl)
yline(ax, 0, '-', 'Color', [0.3 0.55 0.85], 'LineWidth', 1, 'HandleVisibility', 'off');
xlim(ax, xlm); ylim(ax, [-52 2]); grid(ax, 'on');
ps_axes(ax, S, 'xlabel', xl, 'ylabel', 'z (m)', 'title', ttl);
end

function row_(name, v)
fprintf('  %-28s', name); fprintf(' %12.1f', v); fprintf('\n');
end

function v = first_(a), if isempty(a), v = NaN; else, v = a(1); end, end

function [z, d] = coast_(F, dv)
% a real profile from its ocean coast: the last point above -1 m before the
% profile first passes -5 m (behind it: the barrier island and the sound)
zz = F(dv(:))'; k5 = find(zz < -5, 1); k = find(zz(1:k5) > -1, 1, 'last');
d = dv(k:end) - dv(k); z = zz(k:end);
end

function Z = sample_(f, LON, LAT, kx, ky)
lon = double(ncread(f, 'lon')); lat = double(ncread(f, 'lat'));
Z0 = double(ncread(f, 'elevation'));
if size(Z0, 1) == numel(lon), Z0 = Z0'; end
i = lon >= min(LON(:)) - 0.1 & lon <= max(LON(:)) + 0.1;
j = lat >= min(LAT(:)) - 0.1 & lat <= max(LAT(:)) + 0.1;
lon = lon(i); lat = lat(j); Z0 = Z0(j, i);
Z0 = smooth_nan_(Z0, 1 / ((lon(2) - lon(1)) * kx), 1 / ((lat(2) - lat(1)) * ky));
Z = interp2(lon, lat, Z0, LON, LAT);
end

function Zs = smooth_nan_(Z, sx, sy)
kx = -ceil(3 * sx):ceil(3 * sx); ky = (-ceil(3 * sy):ceil(3 * sy))';
K = exp(-ky .^ 2 / (2 * sy ^ 2)) * exp(-kx .^ 2 / (2 * sx ^ 2));
ok = ~isnan(Z); Z0 = Z; Z0(~ok) = 0;
Zs = conv2(Z0, K, 'same') ./ conv2(double(ok), K, 'same'); Zs(~ok) = NaN;
end

function p = zs_(p, Zs)
% the reference shoal with crest depth Zs at the coast: its height above the
% shelf scaled, so the tip moves in proportion and Zs = Zsh is no shoal
if Zs <= p.Zsh, p.Zs = p.h_deep; p.tip_depth = p.h_deep; p.Zs_ = Zs; return; end
r = (Zs - p.Zsh) / (p.Zs - p.Zsh);
p.tip_depth = p.Zsh + r * (p.tip_depth - p.Zsh); p.Zs = Zs;
end
