function pf_sections_energy(varargin)
% pf_sections_energy(...)   paper figure: x-z sections and eddy energy conversions, as Zhao et al. Fig. 9
%
% One column per run (default: reference, upwelling, downwelling, cape only;
% runs in c.exclude or without output are left out), time means over c.span
% averaged over the band y in 'yband' (default 60-140 km: the shoal at
% y0 = 60 km and its wake, to the outflow strip). From ps_energy.
%   top     alongshore velocity v (cm/s), sigma_0 contours (kg/m^3); one
%           colour scale for all columns
%   bottom  depth-integrated conversions to eddy kinetic energy (mW/m^2) against x:
%           C_BT barotropic, -rho0 int <u_h'u_h'> : grad_h u_h dz (blue)
%           C_BC baroclinic, rho0 int <w'b'> dz (red); > 0 feeds the eddies.
%           Shared y limits.
% The shelf-break gate x = 47.5 km dashed. x <= c.Xmax.
% Options: as ps_config, and
%   'runs'    labels (default {PS_R, PS_Wp02, PS_Wm02, PS_cape} in the old sweeps;
%             else the reference, then the wind runs of c.sweeps)
%   'yband'   [from to] km (default [60 140] in the old sweeps, the shoal at
%             y0 = 60 km to the outflow strip; else [40 130], y0 = 50 km)
%   'rho_step' sigma_0 contour step (kg/m^3), [] = automatic

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {});
addParameter(ip, 'yband', []); addParameter(ip, 'rho_step', []);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
if isempty(o.runs)
    if c.legacy, o.runs = {'PS_R', 'PS_Wp02', 'PS_Wm02', 'PS_cape'};
    else
        w = c.sweeps(strcmp({c.sweeps.key}, 'tau')); o.runs = {c.ref};
        if ~isempty(w), o.runs = [o.runs, flip(setdiff(w.labels, {c.ref}, 'stable'))]; end
    end
end
if isempty(o.yband), if c.legacy, o.yband = [60 140]; else, o.yband = [40 130]; end, end
yb = [max(o.yband(1), c.strip), o.yband(2)];

runs = o.runs(~ismember(o.runs, c.exclude));
E = {}; ttl = {};
for k = 1:numel(runs)
    try
        e = ps_energy(c, runs{k}, yb);
    catch err
        fprintf('pf_sections_energy: %s skipped (%s)\n', runs{k}, err.message); continue;
    end
    E{end + 1} = e; ttl{end + 1} = name_(e.r); %#ok<AGROW>
    fprintf('pf_sections_energy: %-10s C_BT %+.3g, C_BC %+.3g mW/m^2 (mean over x <= %g km)\n', runs{k}, ...
            1e3 * mean(e.CBT, 'omitnan'), 1e3 * mean(e.CBC, 'omitnan'), c.Xmax);
end
n = numel(E);
if n == 0, error('pf_sections_energy: none of the runs could be read'); end

vm = 0; cm = 0; sg = [];
for k = 1:n
    vm = max(vm, prctile(abs(100 * E{k}.v(E{k}.wet)), 99.5));
    cm = max([cm; abs(1e3 * [E{k}.CBT; E{k}.CBC])]);
    sg = [sg; E{k}.sig(E{k}.wet)]; %#ok<AGROW>
end
vm = max(vm, 1e-3); cm = 1.1 * max(cm, 1e-6);
lv = levels_(sg, o.rho_step);
zmin = min(cellfun(@(e) min(e.z(any(e.wet, 1))), E)) - 0.5;

f = figure('Color', 'w', 'Position', [40 40 430 * n + 220 820], 'Visible', 'off');
tl = tiledlayout(f, 2, n, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:n
    e = E{k}; x = e.x / 1e3;
    ax = nexttile(tl, k); hold(ax, 'on');
    V = 100 * e.v'; V(~e.wet') = NaN;
    hp = pcolor(ax, x, e.z, V); set(hp, 'EdgeColor', 'none');
    Sg = e.sig'; Sg(~e.wet') = NaN;
    [C, h] = contour(ax, x, e.z, Sg, lv, 'Color', [0.15 0.15 0.15], 'LineWidth', 0.8);
    if ~isempty(C), clabel(C, h, 'FontSize', S.fs_small, 'LabelSpacing', 500); end
    xline(ax, e.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    colormap(ax, S.balance); clim(ax, [-vm vm]);
    set(ax, 'Color', S.land, 'Layer', 'top');
    xlim(ax, [0 c.Xmax]); ylim(ax, [zmin 0]);
    ps_axes(ax, S, 'ylabel', ternary_(k == 1, 'z (m)', ''), 'title', ttl{k});
    set(ax, 'XTickLabel', []);
    if k > 1, set(ax, 'YTickLabel', []); end
    if k == n
        cb = colorbar(ax); cb.Layout.Tile = 'east';
        cb.Label.String = 'v (cm s^{-1})'; cb.FontSize = S.fs; cb.Label.FontSize = S.fs;
    end

    ax = nexttile(tl, n + k); hold(ax, 'on');
    yline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8);
    h1 = plot(ax, x, 1e3 * e.CBT, '-', 'Color', S.col_Q, 'LineWidth', S.lw);
    h2 = plot(ax, x, 1e3 * e.CBC, '-', 'Color', S.col_eke, 'LineWidth', S.lw);
    xline(ax, e.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    xlim(ax, [0 c.Xmax]); ylim(ax, [-cm cm]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, 'conversion (mW m^{-2})', ''));
    if k > 1, set(ax, 'YTickLabel', []); end
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
    if k == 1, legend(ax, [h1 h2], {'C_{BT}', 'C_{BC}'}, 'Location', 'best', 'FontSize', S.fs_small); end
end
fprintf('pf_sections_energy: y %g-%g km, days %g-%g; v to +-%.2g cm/s; isopycnals every %.2g kg/m^3\n', ...
        yb, c.span, vm, median(diff(lv)));
ps_save(f, c, 'pf_sections_energy', S);
end

% ═════════════════════════════════════════════════════════════════════════
function s = name_(r)
if r.iscape, s = 'cape only';
elseif r.tau > 0, s = sprintf('upwelling, \\tau = %g', r.tau);
elseif r.tau < 0, s = sprintf('downwelling, \\tau = %g', r.tau);
else, s = 'reference';
end
end

function lv = levels_(s, st)
s = s(isfinite(s)); if isempty(s), lv = []; return; end
lo = prctile(s, 1); hi = prctile(s, 99);
if isempty(st)
    for st = [0.1 0.2 0.25 0.5 1 2]
        if (hi - lo) / st <= 8, break; end
    end
end
lv = (ceil(lo / st):floor(hi / st)) * st;
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
