function pf_upwelling(varargin)
% pf_upwelling(...)   paper figure: the shoal lifting bottom water to the surface
%
% With no surface heat flux, temperature is a conservative tracer, so cold
% water at the surface over the shoal is water lifted from below. Columns:
% cape only (PS_cape), the reference (PS_R), rough bottom (PS_z2, z0 0.025 m),
% and the strongest upwelling and downwelling winds (PS_Wp02, PS_Wm02).
% Time means over c.span:
%   top     surface temperature anomaly dT_s(x, y) = T_s(x, y) - T_s(x, y_in),
%           against the inflow row at the same x (cmocean 'balance', blue =
%           colder than the water arriving), zoomed on the cape and shoal
%   bottom  along the shoal axis y = y0: mean vertical velocity w (m/day,
%           > 0 up) with isotherms every 'dT' (default 0.5 C)
% Also printed per run: the coldest dT_s over the cape-shoal, and the
% upwelled area (dT_s < -0.2 C, km^2) between the strips.
% Options: as ps_config, 'runs', 'dT', 'zoom' ([x0 x1 y0 y1] km).
% Writes pf_upwelling.png/.pdf.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {'PS_cape', 'PS_R', 'PS_z2', 'PS_Wp02', 'PS_Wm02'});
addParameter(ip, 'dT', 0.5); addParameter(ip, 'zoom', [0 70 30 110]);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
labs = o.runs(~ismember(o.runs, c.exclude)); n = numel(labs); F = cell(1, n);
for k = 1:n
    try, F{k} = ps_fields(c, labs{k}); catch err, fprintf('pf_upwelling: %s skipped (%s)\n', labs{k}, err.message); end
end
ok = ~cellfun(@isempty, F);
if ~any(ok), error('pf_upwelling: no run could be read'); end
inz = @(q) q.x / 1e3 <= o.zoom(2);
iy = @(q) q.y / 1e3 >= o.zoom(3) & q.y / 1e3 <= o.zoom(4);
dm = max(cellfun(@(q) max(abs(q.dT_s(inz(q), iy(q))), [], 'all', 'omitnan'), F(ok)));
dm = max(dm, 0.05);
wm = max(cellfun(@(q) prctile(abs(q.w_ax(isfinite(q.T_ax) & q.x / 1e3 <= 65)) * 86400, 99), F(ok)));

f = figure('Color', 'w', 'Position', [40 40 330 * n + 140, 820], 'Visible', 'off');
tl = tiledlayout(f, 2, n, 'TileSpacing', 'compact', 'Padding', 'compact');
fprintf('\n%-14s %12s %16s\n', 'run', 'min dT_s (C)', 'area dT<-0.2 (km^2)');
for k = 1:n
    q = F{k};
    ax = nexttile(tl, k);
    if isempty(q), axis(ax, 'off'); continue; end
    s = run_title_(q);
    ps_map(ax, q, q.dT_s, S, 'cmap', S.balance, 'clim', [-dm dm], 'x_line', q.r.x_line / 1e3, ...
           'ylabels', k == 1, 'xlabels', false, 'title', s, 'letter', char('a' + k - 1), 'strip', c.strip);
    xlim(ax, o.zoom(1:2)); ylim(ax, o.zoom(3:4));
    a = q.dT_s(:, q.r.ja);
    fprintf('%-14s %12.2f %16.0f\n', q.label, min(a(:), [], 'omitnan'), nnz(a < -0.2) * q.r.dx * q.r.dy / 1e6);
end
cb = colorbar(ax); cb.FontSize = S.fs_cb; cb.Label.String = sprintf('\\DeltaT_s, days %g-%g (°C)', c.span); cb.Label.FontSize = S.fs_cb;
for k = 1:n
    q = F{k};
    ax = nexttile(tl, n + k); hold(ax, 'on');
    if isempty(q), axis(ax, 'off'); continue; end
    x = q.x / 1e3; z = q.z;
    W = q.w_ax * 86400; W(~q.wet_ax) = NaN;
    hp = pcolor(ax, x, z, W'); set(hp, 'EdgeColor', 'none', 'FaceColor', 'interp');
    set(ax, 'Color', S.land); colormap(ax, S.balance); clim(ax, [-wm wm]);
    Tl = floor(min(q.T_ax(:)) / o.dT) * o.dT : o.dT : ceil(max(q.T_ax(:)) / o.dT) * o.dT;
    [C, h] = contour(ax, x, z, q.T_ax', Tl, 'k-', 'LineWidth', 0.6);
    clabel(C, h, 'FontSize', S.fs_small, 'LabelSpacing', 500);
    xlim(ax, [q.r.cape_length / 1e3 - 2, 60]); ylim(ax, [max(q.r.h_deep, -50) 0]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, 'z (m)', ''), 'letter', char('a' + n + k - 1), ...
            'title', sprintf('y = %g km', q.r.y0 / 1e3));
    if k > 1, set(ax, 'YTickLabel', []); end
end
cb = colorbar(ax); cb.FontSize = S.fs_cb; cb.Label.String = 'w (m day^{-1})'; cb.Label.FontSize = S.fs_cb;
ps_save(f, c, 'pf_upwelling', S);
end

function s = run_title_(q)
r = q.r;
if r.tau ~= 0, [~, s] = ps_value(r, 'tau');
elseif r.free_slip || r.z0 ~= 2.5e-4, [~, s] = ps_value(r, 'z0');
elseif r.iscape, s = 'cape only';
else, s = 'reference';
end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
