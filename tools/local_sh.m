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
%               south      [25, y0 - 3 sigma - 5]
%               shoal      [y0 - 3 sigma, y0 + 3 sigma], flank columns only
%                          (deeper than 'flank_frac' of the shelf depth): the
%                          water the shoal acts on, not its mixed crest
%               north      [y0 + 3 sigma + 5, +40 km]
%             The flow decides which outer box is the inflow and which the
%             lee: the sign of the depth-mean v averaged over both. A wind
%             against the current can stall it (|V_in| < 'v_stall', flagged)
%             or reverse it, which moves the wake to the other side.
%   V_in      median depth-mean v in the inflow box (signed, + northward),
%             and v at its surface and bottom wet cells (wind shear)
%   S_h       sqrt(N2) H / (f L), H = |Zsh| - |Zs| (relief), L = shoal_length/2
%   Ro, Fr    |V_in| / (f L), |V_in| / (N_in H)
%   EKE       depth-mean 0.5(<u'u'> + <v'v'>) within each window, mean over
%             the box and the windows
%   wake      (EKE_lee - EKE_in) / V_in^2: the shoal's eddy energy, net of
%             what the wind adds everywhere, per unit inflow energy. (A
%             lee / inflow ratio divides by the nearly quiet inflow and is
%             noise.)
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
%   'v_stall'     |V_in| below this (m/s) is a stalled current (0.005)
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
addParameter(ip, 'v_stall', 0.005);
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
T = table(col(@(r) r.tau), col(@(r) r.dir), col(@(r) r.V), col(@(r) r.Vs), col(@(r) r.Vb), ...
          col(@(r) r.N2(1)), col(@(r) r.N2(2)), col(@(r) r.N2(3)), ...
          col(@(r) r.Sh(1)), col(@(r) r.Sh(2)), col(@(r) r.Sh(3)), col(@(r) r.Ro), col(@(r) r.Fr), ...
          col(@(r) r.eke(1)), col(@(r) r.eke(3)), col(@(r) r.wake), col(@(r) r.stall), ...
          'RowNames', matlab.lang.makeUniqueStrings(cellfun(@(r) r.label, R, 'UniformOutput', false)), ...
          'VariableNames', {'tau', 'dir', 'V_in', 'V_surf', 'V_bot', 'N2_in', 'N2_shoal', 'N2_lee', ...
                            'Sh_in', 'Sh_shoal', 'Sh_lee', 'Ro', 'Fr', 'EKE_in', 'EKE_lee', 'wake', 'stalled'});
r1 = R{1};
fprintf(['\nLocal slope Burger number S_h = N H / (f L), H = %.1f m (relief), L = %.1f km (half the shoal length),\n' ...
         'f = %.3g; N2 the median column stratification in each box over the last %d windows.\n' ...
         'in / lee: the outer boxes, by the direction of the depth-mean flow (dir: + northward, - southward).\n\n'], ...
        r1.H, r1.L / 1e3, r1.f, o.windows);
fprintf('%-14s %7s %4s | %7s %7s %7s | %9s %9s %9s | %6s %6s %6s | %5s %5s | %9s %9s %7s\n', 'run', 'tau', 'dir', ...
        'V in', 'surf', 'bot', 'N2 in', 'N2 shoal', 'N2 lee', 'Sh in', 'shoal', 'lee', 'Ro', 'Fr', 'EKE in', ...
        'EKE lee', 'wake');
fprintf('%s\n', repmat('-', 1, 140));
for k = 1:numel(R)
    r = R{k};
    fl = ''; if r.stall, fl = '  stalled: no inflow'; end
    fprintf('%-14s %7.3f %4s | %7.3f %7.3f %7.3f | %9.2e %9.2e %9.2e | %6.3f %6.3f %6.3f | %5.2f %5.2f | %9.2e %9.2e %7.3f%s\n', ...
            r.label, r.tau, ternary_(r.dir > 0, '+', '-'), r.V, r.Vs, r.Vb, r.N2, r.Sh, r.Ro, r.Fr, ...
            r.eke(1), r.eke(3), r.wake, fl);
end
fprintf('EKE from: %s\n', strjoin(unique(cellfun(@(r) r.eke_src, R, 'UniformOutput', false)), '; '));
fprintf(['\nwake = (EKE_lee - EKE_in) / V_in^2. Chor & Wenegrat: S_h small (bathymetry following, no\n' ...
         'separation) to ~1 (vertically coupled eddies) to >~2.5 (decoupled). If S_h decides it, the wake\n' ...
         'collapses where S_h shoal falls below ~0.2-0.3 whatever the sign of tau; if the inflow decides it,\n' ...
         'the wake follows V_in (stall, reversal) and S_h barely moves.\n' ...
         'tau > 0: upwelling-favourable (with the flow); < 0: downwelling-favourable.\n\n']);

% ── figure ───────────────────────────────────────────────────────────────
if isempty(o.name), o.name = strjoin(unique(cellfun(@(r) r.cluster, R, 'UniformOutput', false))', '__'); end
outdir = fullfile(here, '..', 'plots');
if ~isfolder(outdir), mkdir(outdir); end
pal = double([0x25 0x7d 0xe0; 0xf4 0x72 0x30; 0x00 0xb8 0x94]) / 255;
ink2 = [0.4 0.4 0.4];
tau = col(@(r) r.tau);
st = logical(col(@(r) r.stall));
f = figure('Color', 'w', 'Position', [50 50 1500 1000], 'Visible', 'off');
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); prep_(ax);
nm = {'inflow', 'shoal flanks', 'lee'};
for b = 1:3
    plot(ax, tau, col(@(r) r.Sh(b)), 'o-', 'Color', pal(b, :), 'LineWidth', 2, 'MarkerFaceColor', pal(b, :), ...
         'DisplayName', nm{b});
end
yregion(ax, 0, 0.25, 'FaceColor', [0.85 0.85 0.85], 'FaceAlpha', 0.5, 'HandleVisibility', 'off');
xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
shmax = max(cellfun(@(r) max(r.Sh), R)); ylim(ax, [0, max(0.6, 1.15 * shmax)]);
xlabel(ax, '\tau (N m^{-2}); < 0 downwelling, > 0 upwelling'); ylabel(ax, 'S_h = N H / (f L)');
title(ax, '(a) local slope Burger number (shaded: bathymetry following, < ~0.25)');
legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
% signed, + northward, measured in each run's inflow box
plot(ax, tau, col(@(r) r.V), 'o-', 'Color', 'k', 'LineWidth', 2, 'MarkerFaceColor', 'k', 'DisplayName', 'depth mean');
plot(ax, tau, col(@(r) r.Vs), 's--', 'Color', pal(1, :), 'LineWidth', 1.5, 'DisplayName', 'surface cell');
plot(ax, tau, col(@(r) r.Vb), '^--', 'Color', pal(2, :), 'LineWidth', 1.5, 'DisplayName', 'bottom cell');
yregion(ax, -o.v_stall, o.v_stall, 'FaceColor', [0.85 0.85 0.85], 'FaceAlpha', 0.5, 'HandleVisibility', 'off');
xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
xlabel(ax, '\tau (N m^{-2})'); ylabel(ax, 'v in the inflow box (m s^{-1}, + northward)');
title(ax, '(b) the current reaching the shoal (shaded: stalled)');
legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
plot(ax, tau, col(@(r) r.eke(1)), 'o-', 'Color', pal(1, :), 'LineWidth', 2, 'MarkerFaceColor', pal(1, :), 'DisplayName', 'inflow');
plot(ax, tau, col(@(r) r.eke(3)), 'o-', 'Color', pal(3, :), 'LineWidth', 2, 'MarkerFaceColor', pal(3, :), 'DisplayName', 'lee');
set(ax, 'YScale', 'log');
xline(ax, 0, ':', 'Color', ink2, 'HandleVisibility', 'off');
xlabel(ax, '\tau (N m^{-2})'); ylabel(ax, 'EKE, depth mean (m^2 s^{-2})');
title(ax, '(c) EKE in the inflow and in the lee (whichever side that is)');
legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
x = col(@(r) r.Sh(2)); yv = col(@(r) r.wake);
cl = max(abs(tau)); if cl == 0, cl = 1; end
scatter(ax, x(~st), yv(~st), 70, tau(~st), 'filled', 'MarkerEdgeColor', 'k');
for k = 1:numel(R)
    if st(k), continue; end
    text(ax, x(k), yv(k), ['  ' R{k}.label], 'FontSize', 8, 'Color', ink2, 'Interpreter', 'none');
end
colormap(ax, diverging_()); clim(ax, [-1 1] * cl);
cb = colorbar(ax); cb.Label.String = '\tau (N m^{-2})';
xregion(ax, 0, 0.25, 'FaceColor', [0.85 0.85 0.85], 'FaceAlpha', 0.5);
yline(ax, 0, ':', 'Color', ink2);
xlim(ax, [0, max(0.6, 1.15 * max(x))]);
xlabel(ax, 'S_h at the shoal flanks'); ylabel(ax, '(EKE_{lee} - EKE_{in}) / V_{in}^2');
ttl = '(d) does the wake follow the local S_h?';
if any(st), ttl = sprintf('%s (stalled, not shown: %s)', ttl, strjoin(cellfun(@(r) r.label, R(st), 'UniformOutput', false), ', ')); end
title(ax, ttl, 'Interpreter', 'none');
title(tl, sprintf('Local S_h, the inflow and the wake (last %d windows)', o.windows), 'FontWeight', 'bold');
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
N2 = nan(1, 3); eke = nan(1, 3); vdm = nan(1, 3); vsf = nan(1, 3); vbt = nan(1, 3);
for b = 1:3
    by = yk >= boxes{b}(1) & yk <= boxes{b}(2);
    if ~any(by) || ~any(bx), continue; end
    i0 = find(bx, 1); ni = nnz(bx); j0 = find(by, 1); nj = nnz(by);
    n2 = []; ek = []; vm = []; vs = []; vb = [];
    for t = use
        rd = @(v) double(ncread(fa, v, [i0 j0 1 t], [ni nj nz 1]));
        Tt = rd('T'); S = rd('S');
        wet = Tt ~= 0 & isfinite(Tt);
        B = g * (alpha * Tt - beta * S);
        [n2c, Hc] = column_n2_(B, wet, z);
        if b == 2                                           % flanks: off the crest
            n2c(Hc < o.flank_frac * abs(Zsh)) = NaN;
            if all(isnan(n2c(:)))
                warning('local_sh: %s has no flank columns deeper than %.0f m in the shoal box', r.label, ...
                        o.flank_frac * abs(Zsh));
            end
        end
        n2(end + 1) = median(n2c(:), 'omitnan');            %#ok<AGROW>
        U = rd(un); V = rd(vn);
        if have3d
            UU = rd('uu'); VV = rd('vv');
            e = 0.5 * (max(UU - U.^2, 0) + max(VV - V.^2, 0));
            e(~wet) = NaN;
            ek(end + 1) = mean(mean(e, 3, 'omitnan'), 'all', 'omitnan');   %#ok<AGROW>
        end
        [vt, vbb] = topbot_(V, wet, z);
        V(~wet) = NaN;
        vm(end + 1) = median(mean(V, 3, 'omitnan'), 'all', 'omitnan');   %#ok<AGROW>
        vs(end + 1) = median(vt(:), 'omitnan'); vb(end + 1) = median(vbb(:), 'omitnan');  %#ok<AGROW>
    end
    if ~have3d && ~strcmp(r.eke_src, 'none')
        us = squeeze(double(ncread(ft, pick_(ft, {'u_c', 'u'}), [i0 j0 1 kt(1)], [ni nj 1 numel(kt)])));
        vsl = squeeze(double(ncread(ft, pick_(ft, {'v_c', 'v'}), [i0 j0 1 kt(1)], [ni nj 1 numel(kt)])));
        e = 0.5 * (var(us, 0, 3) + var(vsl, 0, 3));
        e(all(us == 0, 3) & all(vsl == 0, 3)) = NaN;        % land
        ek = mean(e, 'all', 'omitnan');
    end
    N2(b) = mean(n2, 'omitnan'); eke(b) = mean(ek, 'omitnan');
    vdm(b) = mean(vm, 'omitnan'); vsf(b) = mean(vs, 'omitnan'); vbt(b) = mean(vb, 'omitnan');
end
% which way does the current go? the depth-mean v over both outer boxes
r.dir = sign(mean(vdm([1 3]), 'omitnan')); if r.dir == 0 || isnan(r.dir), r.dir = 1; end
if r.dir > 0, ord = [1 2 3]; else, ord = [3 2 1]; end       % [inflow shoal lee]
r.N2 = N2(ord); r.eke = eke(ord);
r.V = vdm(ord(1)); r.Vs = vsf(ord(1)); r.Vb = vbt(ord(1));
r.Sh = sqrt(max(r.N2, 0)) * r.H / (r.f * r.L);
r.stall = abs(r.V) < o.v_stall;
r.Ro = abs(r.V) / (r.f * r.L);
r.Fr = abs(r.V) / (sqrt(max(r.N2(1), eps)) * r.H);
r.wake = (r.eke(3) - r.eke(1)) / r.V^2;
if r.stall, r.wake = NaN; end                              % no inflow: no lee to speak of
end

function [xt, xb, Hc] = topbot_(X, wet, z)
% per column: X at the top and the bottom wet cell, and their z gap
[nx, ny, nz] = size(X);
kk = reshape(1:nz, 1, 1, []);
if z(end) < z(1), X = flip(X, 3); wet = flip(wet, 3); z = flip(z); end   % ascending
ktop = max(wet .* kk, [], 3);
kbot = min(wet .* kk + ~wet * (nz + 1), [], 3);
ok = ktop > kbot;
[I, J] = ndgrid(1:nx, 1:ny);
xt = nan(nx, ny); xb = nan(nx, ny); Hc = zeros(nx, ny);
it = sub2ind(size(X), I(ok), J(ok), ktop(ok)); ib = sub2ind(size(X), I(ok), J(ok), kbot(ok));
xt(ok) = X(it); xb(ok) = X(ib);
Hc(ok) = z(ktop(ok)) - z(kbot(ok));
end

function [n2, Hc] = column_n2_(B, wet, z)
% per column: (b at the top wet cell - b at the bottom wet cell) / their z gap
[bt, bb, Hc] = topbot_(B, wet, z);
n2 = (bt - bb) ./ Hc;
n2(Hc == 0) = NaN;
end

function s = ternary_(c, a, b)
if c, s = a; else, s = b; end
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
