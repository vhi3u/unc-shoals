function pf_sections_energy(varargin)
% pf_sections_energy(...)   paper figure: x-z sections and eddy energy conversions, as Zhao et al. Fig. 9
%
% One column per run (default: reference, upwelling, downwelling, cape only;
% runs in c.exclude or without output are left out), time means over c.span
% averaged over the band y in 'yband' (default 60-140 km: the shoal at
% y0 = 60 km and its wake, to the outflow strip). From ps_energy.
%   top     alongshore velocity v (cm/s), sigma_0 contours (kg/m^3); one
%           colour scale for all columns
%   bottom  depth-integrated conversions to eddy kinetic energy per unit density
%           (m^3 s^-3, as Zhao et al. Fig. 9; ps_energy's W/m^2 over rho0) against x:
%           C_BT barotropic, -int <u_h'u_h'> : grad_h u_h dz (blue)
%           C_BC baroclinic, int <w'b'> dz (red); > 0 feeds the eddies.
%           Shared y limits.
% The shelf-break gate x = x_line (jet_xs, 63.5 km) dashed. x <= c.Xmax.
% Options: as ps_config, and
%   'runs'    labels (default {PS_R, PS_Wp02, PS_Wm02, PS_cape} in the old sweeps;
%             else the reference, then the wind runs of c.sweeps)
%   'yband'   [from to] km (default [60 140] in the old sweeps, the shoal at
%             y0 = 60 km to the outflow strip; else y0 - 10 km to Ly - strip from the
%             reference's geometry: [40 130] for Ly 150, y0 50; [90 180] for Ly 200, y0 100;
%             a run whose exterior shelf current is southward (downwelling past reversal,
%             |tau| > rho0 C_d v0^2) gets it mirrored about its y0, south of the shoal:
%             [20 110] for Ly 200, y0 100)
%   'rho_step' sigma_0 contour step (kg/m^3), [] = automatic
%   'sweep'   'v0', 'Zs' or 'Ls': one column per run of that sweep (c.sweeps, by
%             value), titled with its value, in place of 'runs'; written as
%             pf_sections_energy_<sweep>.png (extra/)

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {});
addParameter(ip, 'yband', []); addParameter(ip, 'rho_step', []); addParameter(ip, 'sweep', '');
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
if ~isempty(o.sweep)
    w = c.sweeps(strcmp({c.sweeps.key}, o.sweep));
    if isempty(w), error('pf_sections_energy: no %s sweep in %s', o.sweep, c.cluster); end
    o.runs = w.labels;
elseif isempty(o.runs)
    if c.legacy, o.runs = {'PS_R', 'PS_Wp02', 'PS_Wm02', 'PS_cape'};
    else
        o.runs = [{c.ref}, wind_pair_(c)];        % the reference, then upwelling and downwelling at |tau| 0.02
    end
end
dflt = isempty(o.yband) && ~c.legacy;      % the band from the geometry: mirrored about y0 when the shelf flow runs south
if isempty(o.yband)
    if c.legacy, o.yband = [60 140];
    else                                   % the shoal's start to the north strip, from the reference's geometry
        rr = ps_run(c, c.ref); o.yband = [rr.y0 / 1e3 - 10, rr.Ly / 1e3 - c.strip];   % [40 130] for Ly 150, y0 50
    end
end
yb = [max(o.yband(1), c.strip), o.yband(2)];

runs = o.runs(~ismember(o.runs, c.exclude));
E = {}; ttl = {};
for k = 1:numel(runs)
    try
        ybk = yb; south = false;
        if dflt                        % downstream of the shoal: south of it when the exterior shelf current is southward
            rk = ps_run(c, runs{k}); south = southward_(rk);
            if south, ybk = 2 * rk.y0 / 1e3 - fliplr(o.yband); ybk = [max(ybk(1), c.strip), min(ybk(2), rk.Ly / 1e3 - c.strip)]; end
        end
        e = ps_energy(c, runs{k}, ybk);
    catch err
        fprintf('pf_sections_energy: %s skipped (%s)\n', runs{k}, err.message); continue;
    end
    e.CBT = e.CBT / c.rho0; e.CBC = e.CBC / c.rho0;            % W/m^2 -> m^3 s^-3
    if isempty(o.sweep), t = name_(e.r); else, [~, t] = ps_value(e.r, o.sweep); end
    E{end + 1} = e; ttl{end + 1} = t; %#ok<AGROW>
    fprintf('pf_sections_energy: %-10s C_BT %+.3g, C_BC %+.3g m^3/s^3 (mean over x <= %g km; y %g-%g km%s)\n', runs{k}, ...
            mean(e.CBT, 'omitnan'), mean(e.CBC, 'omitnan'), c.Xmax, ybk, ternary_(south, ', south of the shoal', ''));
end
n = numel(E);
if n == 0, error('pf_sections_energy: none of the runs could be read'); end

vm = 0; cm = 0; sg = [];
for k = 1:n
    vm = max(vm, prctile(abs(E{k}.v(E{k}.wet)), 99.5));
    cm = max([cm; abs([E{k}.CBT; E{k}.CBC])]);
    sg = [sg; E{k}.sig(E{k}.wet)]; %#ok<AGROW>
end
vm = max(vm, 1e-5); cm = 1.1 * max(cm, 1e-9);
lv = levels_(sg, o.rho_step);
zmin = min(cellfun(@(e) min(e.z(any(e.wet, 1))), E)) - 0.5;

[~, ~, L0] = ps_layout(1, 1); close(gcf);              % panels the size of pf_reference_still's x-z sections
[f, pos, L] = ps_layout(repmat(L0.map_w, 1, n), [L0.xz_h L0.xz_h], 'gy', 44, ...
                        'margin', [L0.left + 25 L0.bottom L0.cb_gap + L0.cb_w + 95 L0.top + 46]);
for k = 1:n
    e = E{k}; x = e.x / 1e3;
    ax = axes(f, 'Position', pos(1, k)); hold(ax, 'on');
    V = e.v'; V(~e.wet') = NaN;                                 % m/s
    hp = pcolor(ax, x, e.z, V); set(hp, 'EdgeColor', 'none', 'FaceColor', 'interp');
    Sg = e.sig'; Sg(~e.wet') = NaN;
    [C, h] = contour(ax, x, e.z, Sg, lv, 'Color', [0.1 0.1 0.1], 'LineWidth', S.lw_iso);
    if ~isempty(C), clabel(C, h, 'FontSize', S.fs_small, 'LabelSpacing', 500); end
    xline(ax, e.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    colormap(ax, S.balance); clim(ax, [-vm vm]);
    set(ax, 'Color', S.land, 'Layer', 'top');
    xlim(ax, [0 c.Xmax]); ylim(ax, [zmin 0]);
    ps_axes(ax, S, 'ylabel', ternary_(k == 1, 'z (m)', ''), 'title', ttl{k});
    set(ax, 'XTickLabel', []);
    if k > 1, set(ax, 'YTickLabel', []); end
    ax.Position = pos(1, k);
    if k == n, ps_cbar(ax, L, S, 'v (m s^{-1})'); end

    ax = axes(f, 'Position', pos(2, k)); hold(ax, 'on');
    yline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8);
    h1 = plot(ax, x, e.CBT, '-', 'Color', S.col_Q, 'LineWidth', S.lw_line);        % m^3 s^-3
    h2 = plot(ax, x, e.CBC, '-', 'Color', S.col_eke, 'LineWidth', S.lw_line);
    xline(ax, e.r.x_line / 1e3, '--', 'Color', S.gate, 'LineWidth', 1);
    xlim(ax, [0 c.Xmax]); ylim(ax, [-cm cm]);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'ylabel', ternary_(k == 1, 'Conversion (m^3 s^{-3})', ''));
    ax.YAxis.Exponent = floor(log10(cm));
    if k > 1, set(ax, 'YTickLabel', []); end
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
    if k == 1, legend(ax, [h1 h2], {'C_{BT}', 'C_{BC}'}, 'Location', 'best', 'FontSize', S.fs_small); end
    ax.Position = pos(2, k);
end
fprintf('pf_sections_energy: y %g-%g km, days %g-%g; v to +-%.2g m/s; isopycnals every %.2g kg/m^3\n', ...
        yb, c.span, vm, median(diff(lv)));
nm = 'pf_sections_energy'; if ~isempty(o.sweep), nm = [nm '_' o.sweep]; end
ps_save(f, c, nm, S);
end

% ═════════════════════════════════════════════════════════════════════════
function s = name_(r)
if r.iscape, s = 'Cape only';
elseif r.tau > 0, s = {'Upwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};      % two lines: the panels are narrow
elseif r.tau < 0, s = {'Downwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};
else, s = {'No wind stress', ''};
end
end

function L = wind_pair_(c)
% the upwelling and downwelling runs at |tau| = 0.02 N/m^2 (else the strongest of each sign)
L = {}; if ~isfile(c.toml), return; end
w = c.sweeps(strcmp({c.sweeps.key}, 'tau')); if isempty(w), return; end
T = read_sweep_table(c.toml); lab = {T.run_label};
tau = arrayfun(@(k) getf_(T(find(strcmp(lab, w.labels{k}), 1))), 1:numel(w.labels));
for sg = [1 -1]
    i = find(sign(tau) == sg); if isempty(i), continue; end
    [~, j] = min(abs(abs(tau(i)) - 0.02) - 1e-6 * abs(tau(i)));
    L{end + 1} = w.labels{i(j)}; %#ok<AGROW>
end
end

function v = getf_(r), if isfield(r, 'wind_stress'), v = r.wind_stress; else, v = 0; end, end

function s = southward_(r)
% the exterior shelf current southward: v0^2 + tau / (rho0 C_d) < 0, C_d from the log law at
% half the smallest cell (src/flow_over_shoals_sweep.jl's wind_exterior)
Cd = (0.4 / log(min(r.dz) / 2 / r.z0))^2;
s = r.v0^2 + r.tau / 1024 / Cd < 0;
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
