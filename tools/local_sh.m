function T = local_sh(items, varargin)
% T = local_sh(items, ...)
%
% Does wind kill the shoal's wake by moving the shelf across Chor & Wenegrat's
% regime boundary? Their slope Burger number S_h = N H / (f L) organises the
% regimes: small S_h (<~0.2-0.3) is "bathymetry following", no separation and
% no eddies at the tip; S_h ~ 1 sheds eddies. Wind changes the shelf's
% stratification a lot (cluster_weakwind250_120: N2 from 0.5% to 166% of
% ambient), so S_h measured with the LOCAL N, not the inflow's, may decide
% whether the wake survives.
%
% Per run, from the time-mean fields (time_avg_3d, last 'windows' records):
%   N2        column stratification, (b_top - b_bot) / depth per column,
%             median over the wet columns of a box; b = g (alpha T - beta S)
%             with the run's own alpha, beta (metadata front_alpha/beta,
%             else the linear EOS 1.67e-4 / 7.8e-4)
%   boxes     (km) x in [2, shoal_length]; alongshore, with y0 = shoal_y0
%             and sigma the shoal's half-width:
%               upstream   [25, y0 - 3 sigma - 5]       the water arriving
%               shoal      [y0 - 3 sigma, y0 + 3 sigma], flank columns only
%                          (deeper than 'flank_frac' of the shelf depth): the
%                          water the shoal acts on, not its mixed crest (the
%                          Gaussian flanks lie between 1 and 3 sigma)
%               lee        [y0 + 3 sigma + 5, +40 km]   the wake
%   S_h       sqrt(N2) H / (f L), H = |Zsh| - |Zs| (relief), L = shoal_length/2
%   Ro, Fr    V / (f L), V / (N H), with V the depth-mean v in the upstream box
%   EKE       depth-mean 0.5(<u'u'> + <v'v'>) within each window, mean over
%             the box and the windows; lee / upstream is the wake's own share
%             (wind adds variance everywhere; the ratio isolates the shoal)
%
% items: cluster names (every run in it) and/or 'cluster/label' for single
% runs, under the sweep_output root. Default: the weak-wind cluster and its
% unforced reference at the same resolution and geometry,
%   {'cluster_weakwind250_120', 'cluster_res250_120/R250_Zs05'}
%
% Options:
%   'root'        sweep_output root (default: derecho scratch, or ../sweep_output)
%   'windows'     last records of time_avg_3d averaged (default 3)
%   'flank_frac'  shoal-box columns deeper than this fraction of |Zsh| (0.75)
%   'lee_len'     lee box length, km (40)
%   'name'        figure name
% Prints a table, returns it, writes plots/local_sh_<name>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'windows', 3);
addParameter(ip, 'flank_frac', 0.75);
addParameter(ip, 'lee_len', 40);
addParameter(ip, 'name', '');
parse(ip, varargin{:});
o = ip.Results;
if nargin < 1 || isempty(items), items = {'cluster_weakwind250_120', 'cluster_res250_120/R250_Zs05'}; end
if ischar(items) || isstring(items), items = cellstr(items); end

% ── expand items into run folders ────────────────────────────────────────
runs = {};
for k = 1:numel(items)
    it = items{k};
    p = fullfile(o.root, it);
    if isfolder(p) && ~isempty(dir(fullfile(p, 'time_avg_3d_*.nc')))
        runs{end + 1} = p;                                   %#ok<AGROW>
    elseif isfolder(p)                                      % a cluster
        d = dir(fullfile(p, 'sweep_*'));
        d = d([d.isdir]);
        for j = 1:numel(d)
            if ~isempty(dir(fullfile(p, d(j).name, 'time_avg_3d_*.nc')))
                runs{end + 1} = fullfile(p, d(j).name);     %#ok<AGROW>
            end
        end
    else                                                    % cluster/label
        [cl, lab] = fileparts(it);
        d = dir(fullfile(o.root, cl, ['*' lab]));
        d = d([d.isdir]);
        d = d(~cellfun(@isempty, regexp({d.name}, ['(^|_)' regexptranslate('escape', lab) '$'], 'once')));
        if isempty(d), warning('local_sh: no run %s under %s', it, o.root); continue; end
        runs{end + 1} = fullfile(d(1).folder, d(1).name);   %#ok<AGROW>
    end
end
if isempty(runs), error('local_sh: no runs found for {%s} under %s', strjoin(items, ', '), o.root); end

R = cell(numel(runs), 1);
for k = 1:numel(runs)
    R{k} = one_(runs{k}, o);
end
R = R(~cellfun(@isempty, R));
[~, ord] = sort(cellfun(@(r) r.tau, R));
R = R(ord);

% ── table ────────────────────────────────────────────────────────────────
col = @(f) cellfun(f, R);
T = table(col(@(r) r.tau), col(@(r) r.N2(1)), col(@(r) r.N2(2)), col(@(r) r.N2(3)), ...
          col(@(r) r.Sh(1)), col(@(r) r.Sh(2)), col(@(r) r.Sh(3)), col(@(r) r.V), col(@(r) r.Ro), col(@(r) r.Fr), ...
          col(@(r) r.eke(1)), col(@(r) r.eke(3)), col(@(r) r.eke(3) / r.eke(1)), ...
          'RowNames', matlab.lang.makeUniqueStrings(cellfun(@(r) r.label, R, 'UniformOutput', false)), ...
          'VariableNames', {'tau', 'N2_up', 'N2_shoal', 'N2_lee', 'Sh_up', 'Sh_shoal', 'Sh_lee', 'V_up', ...
                            'Ro', 'Fr', 'EKE_up', 'EKE_lee', 'EKE_ratio'});
r1 = R{1};
fprintf(['\nLocal slope Burger number S_h = N H / (f L), H = %.1f m (relief), L = %.1f km (half the shoal length),\n' ...
         'f = %.3g; N2 the median column stratification in each box over the last %d windows.\n\n'], ...
        r1.H, r1.L / 1e3, r1.f, o.windows);
fprintf('%-18s %7s | %9s %9s %9s | %6s %6s %6s | %6s %5s %5s | %9s %9s %6s\n', 'run', 'tau', 'N2 up', 'N2 shoal', ...
        'N2 lee', 'Sh up', 'shoal', 'lee', 'V up', 'Ro', 'Fr', 'EKE up', 'EKE lee', 'lee/up');
fprintf('%s\n', repmat('-', 1, 126));
for k = 1:numel(R)
    r = R{k};
    fprintf('%-18s %7.3f | %9.2e %9.2e %9.2e | %6.3f %6.3f %6.3f | %6.3f %5.2f %5.2f | %9.2e %9.2e %6.2f\n', ...
            r.label, r.tau, r.N2, r.Sh, r.V, r.Ro, r.Fr, r.eke(1), r.eke(3), r.eke(3) / r.eke(1));
end
fprintf('EKE from: %s\n', strjoin(unique(cellfun(@(r) r.eke_src, R, 'UniformOutput', false)), '; '));
fprintf(['\nChor & Wenegrat: S_h small (bathymetry following, no separation) to ~1 (vertically coupled eddies)\n' ...
         'to >~2.5 (decoupled). If the wake (EKE lee/up) collapses where S_h shoal falls below ~0.2-0.3,\n' ...
         'whatever the sign of tau, wind kills the wake by moving the shelf across that boundary.\n' ...
         'tau > 0: upwelling-favourable (with the flow); < 0: downwelling-favourable.\n\n']);

% ── figure ───────────────────────────────────────────────────────────────
if isempty(o.name), o.name = strjoin(unique(cellfun(@(r) r.cluster, R, 'UniformOutput', false))', '__'); end
outdir = fullfile(here, '..', 'plots');
if ~isfolder(outdir), mkdir(outdir); end
pal = double([0x25 0x7d 0xe0; 0xf4 0x72 0x30; 0x00 0xb8 0x94]) / 255;
ink2 = [0.4 0.4 0.4];
tau = col(@(r) r.tau);
f = figure('Color', 'w', 'Position', [50 50 1800 520], 'Visible', 'off');
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl); prep_(ax);
nm = {'upstream', 'shoal flanks', 'lee'};
for b = 1:3
    plot(ax, tau, col(@(r) r.Sh(b)), 'o-', 'Color', pal(b, :), 'LineWidth', 2, 'MarkerFaceColor', pal(b, :), ...
         'DisplayName', nm{b});
end
yregion(ax, 0, 0.25, 'FaceColor', [0.85 0.85 0.85], 'FaceAlpha', 0.5, 'HandleVisibility', 'off');
xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
shmax = max(cellfun(@(r) max(r.Sh), R)); ylim(ax, [0, max(0.6, 1.15 * shmax)]);
xlabel(ax, '\tau (N m^{-2}); < 0 downwelling, > 0 upwelling'); ylabel(ax, 'S_h = N H / (f L)');
title(ax, 'local slope Burger number (shaded: bathymetry-following, < ~0.25)');
legend(ax, 'Location', 'best');
ax = nexttile(tl); prep_(ax);
plot(ax, tau, col(@(r) r.eke(1)), 'o-', 'Color', pal(1, :), 'LineWidth', 2, 'MarkerFaceColor', pal(1, :), 'DisplayName', 'upstream');
plot(ax, tau, col(@(r) r.eke(3)), 'o-', 'Color', pal(3, :), 'LineWidth', 2, 'MarkerFaceColor', pal(3, :), 'DisplayName', 'lee');
set(ax, 'YScale', 'log');
xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
xlabel(ax, '\tau (N m^{-2})'); ylabel(ax, 'EKE, depth mean (m^2 s^{-2})');
title(ax, 'EKE upstream and in the lee');
legend(ax, 'Location', 'best');
ax = nexttile(tl); prep_(ax);
x = col(@(r) r.Sh(2)); yv = col(@(r) r.eke(3) / r.eke(1));
scatter(ax, x, yv, 60, tau, 'filled', 'MarkerEdgeColor', 'k');
colormap(ax, diverging_()); cl = max(abs(tau)); if cl == 0, cl = 1; end; clim(ax, [-1 1] * cl);
cb = colorbar(ax); cb.Label.String = '\tau (N m^{-2})';
for k = 1:numel(R)
    text(ax, x(k), yv(k), ['  ' R{k}.label], 'FontSize', 8, 'Color', ink2, 'Interpreter', 'none');
end
xregion(ax, 0, 0.25, 'FaceColor', [0.85 0.85 0.85], 'FaceAlpha', 0.5);
yline(ax, 1, ':', 'Color', ink2);
set(ax, 'YScale', 'log');
xlim(ax, [0, max(0.6, 1.15 * max(x))]);
xlabel(ax, 'S_h at the shoal flanks'); ylabel(ax, 'EKE lee / upstream');
title(ax, 'does the wake follow the local S_h?');
title(tl, sprintf('Local S_h and the wake (last %d windows)', o.windows), 'FontWeight', 'bold');
png = fullfile(outdir, ['local_sh_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_(d, o)
r = [];
fa = dir(fullfile(d, 'time_avg_3d_*.nc')); fm = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(fa), warning('local_sh: no time_avg_3d in %s', d); return; end
fa = fullfile(d, fa(1).name);
if isempty(fm), fm = ''; else, fm = fullfile(d, fm(1).name); end
[cl, folder] = fileparts(d); [~, r.cluster] = fileparts(cl);
r.label = regexprep(folder, '^sweep_(\d+_)?', '');
% geometry and forcing (defaults: the sweep's, as in shoal_bathymetry.m)
Ly = att_(fm, 'Ly', 200e3);
y0 = att_(fm, 'shoal_y0', Ly / 2); sig = att_(fm, 'sigma', 8e3);
Ls = att_(fm, 'shoal_length', 40e3); Zs = att_(fm, 'Zs', -5); Zsh = att_(fm, 'Zsh', -25);
r.tau = att_(fm, 'wind_stress_mean', att_(fm, 'wind_stress', 0));
alpha = att_(fm, 'front_alpha', 1.67e-4); beta = att_(fm, 'front_beta', 7.8e-4);
r.f = 2 * 7.292115e-5 * sind(35.2480);
r.H = abs(Zsh) - abs(Zs); r.L = Ls / 2;
g = 9.81;

x = double(rd_(fa, {'x_caa', 'xC', 'xc'})); y = double(rd_(fa, {'y_aca', 'yC', 'yc'}));
z = double(rd_(fa, {'z_aac', 'zC', 'zc'})); z = z(:);
nt = numel(ncread(fa, 'time'));
use = max(1, nt - o.windows + 1):nt;
nx = numel(x); ny = numel(y); nz = numel(z);
xk = x / 1e3; yk = y / 1e3;
bx = xk >= 2 & xk <= Ls / 1e3;
boxes = {[25, (y0 - 3 * sig) / 1e3 - 5], [(y0 - 3 * sig) / 1e3, (y0 + 3 * sig) / 1e3], ...
         [(y0 + 3 * sig) / 1e3 + 5, min((y0 + 3 * sig) / 1e3 + 5 + o.lee_len, Ly / 1e3 - 25)]};
un = pick_(fa, {'u_c', 'u'}); vn = pick_(fa, {'v_c', 'v'});
info = ncinfo(fa); have3d = all(ismember({'uu', 'vv'}, {info.Variables.Name}));
r.eke_src = '3D <u''u''> within windows';
if ~have3d
    % older runs: EKE from the surface slices instead (top_*.nc), the time
    % variance over the same last windows
    ft = dir(fullfile(d, 'top_*.nc'));
    if isempty(ft)
        warning('local_sh: %s has neither uu/vv nor a top_ slice: no EKE', r.label);
        r.eke_src = 'none';
    else
        ft = fullfile(d, ft(1).name);
        tt = double(ncread(ft, 'time'));
        ta = double(ncread(fa, 'time'));
        t0 = ta(use(1)) - (ta(min(2, end)) - ta(1)) * (numel(ta) > 1);
        kt = find(tt > t0);
        r.eke_src = 'surface slices, time variance';
    end
end
r.N2 = nan(1, 3); r.eke = nan(1, 3); r.Sh = nan(1, 3);
for b = 1:3
    by = yk >= boxes{b}(1) & yk <= boxes{b}(2);
    if ~any(by) || ~any(bx), continue; end
    i0 = find(bx, 1); ni = nnz(bx); j0 = find(by, 1); nj = nnz(by);
    n2 = []; ek = []; vv_ = [];
    for t = use
        rd = @(v) double(ncread(fa, v, [i0 j0 1 t], [ni nj nz 1]));
        T = rd('T'); S = rd('S');
        wet = T ~= 0 & isfinite(T);
        B = g * (alpha * T - beta * S);
        [n2c, Hc] = column_n2_(B, wet, z);
        if b == 2                                           % flanks: off the crest
            n2c(Hc < o.flank_frac * abs(Zsh)) = NaN;
        end
        n2(end + 1) = median(n2c(:), 'omitnan');            %#ok<AGROW>
        if b == 2 && all(isnan(n2c(:)))
            warning('local_sh: %s has no flank columns deeper than %.0f m in the shoal box', r.label, ...
                    o.flank_frac * abs(Zsh));
        end
        U = rd(un); V = rd(vn);
        if have3d
            UU = rd('uu'); VV = rd('vv');
            e = 0.5 * (max(UU - U.^2, 0) + max(VV - V.^2, 0));
            e(~wet) = NaN;
            ek(end + 1) = mean(mean(e, 3, 'omitnan'), 'all', 'omitnan');   %#ok<AGROW>
        end
        V(~wet) = NaN;
        vv_(end + 1) = median(mean(V, 3, 'omitnan'), 'all', 'omitnan');  %#ok<AGROW>
    end
    if ~have3d && ~strcmp(r.eke_src, 'none')
        us = squeeze(double(ncread(ft, pick_(ft, {'u_c', 'u'}), [i0 j0 1 kt(1)], [ni nj 1 numel(kt)])));
        vs = squeeze(double(ncread(ft, pick_(ft, {'v_c', 'v'}), [i0 j0 1 kt(1)], [ni nj 1 numel(kt)])));
        e = 0.5 * (var(us, 0, 3) + var(vs, 0, 3));
        e(all(us == 0, 3) & all(vs == 0, 3)) = NaN;          % land
        ek = mean(e, 'all', 'omitnan');
    end
    r.N2(b) = mean(n2, 'omitnan'); r.eke(b) = mean(ek, 'omitnan');
    if b == 1, r.V = mean(vv_, 'omitnan'); end
    r.Sh(b) = sqrt(max(r.N2(b), 0)) * r.H / (r.f * r.L);
end
r.Ro = r.V / (r.f * r.L);
r.Fr = r.V / (sqrt(max(r.N2(1), eps)) * r.H);
end

function [n2, Hc] = column_n2_(B, wet, z)
% per column: (b at the top wet cell - b at the bottom wet cell) / their z gap
[nx, ny, nz] = size(B);
kk = reshape(1:nz, 1, 1, []);
[~, up] = max(z); upward = up == nz;                       % z ascending?
if ~upward, B = flip(B, 3); wet = flip(wet, 3); z = flip(z); end
ktop = max(wet .* kk, [], 3);
kbot = min(wet .* kk + ~wet * (nz + 1), [], 3);
ok = ktop > kbot;
[I, J] = ndgrid(1:nx, 1:ny);
n2 = nan(nx, ny); Hc = zeros(nx, ny);
it = sub2ind(size(B), I(ok), J(ok), ktop(ok)); ib = sub2ind(size(B), I(ok), J(ok), kbot(ok));
dzc = z(ktop(ok)) - z(kbot(ok));
n2(ok) = (B(it) - B(ib)) ./ dzc;
Hc(ok) = dzc;
end

function prep_(ax)
hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', [0.4 0.4 0.4], 'YColor', [0.4 0.4 0.4]);
end

function cm = diverging_()
blue = double([0x17 0x57 0xac]) / 255; mid = double([0xef 0xef 0xef]) / 255; red = double([0xb5 0x2a 0x2b]) / 255;
n = 128; s = linspace(0, 1, n)';
cm = [blue + (mid - blue) .* s; mid + (red - mid) .* s(2:end)];
end

function v = att_(f, name, default)
v = default;
if isempty(f), return; end
try
    a = ncreadatt(f, '/', name);
    if isnumeric(a), v = double(a); end
catch
end
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('local_sh: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
error('local_sh: none of {%s} in %s', strjoin(names, ', '), f);
end
