function T = eke_pv(runs, varargin)
% T = eke_pv(runs, ...)
%
% Horizontal sections of eddy kinetic energy and Ertel PV at one depth, one
% column per run, in the style of Chor & Wenegrat (2025, JPO) Figs. 3 and 5.
% The default depth, z = -12 m, is mid-depth on the 24 m shelf, so the
% shoal crest and the cape are dry and show grey like their headland.
%
% FROM time_avg_3d_*.nc, over the last 'windows' averaging windows (5 days
% each in cape_dye runs, which is all DSE/DSV runs; 10 days otherwise):
%   row 1  EKE = (<u'^2> + <v'^2> + <w'^2>) / 2, log10. Primes are
%          deviations from the mean over the windows used, so with one
%          window this is the variance at periods shorter than the window.
%   row 2  Ertel PV of the time-mean flow,
%            q = (f + dV/dx - dU/dy) dB/dz - dV/dz dB/dx + dU/dz dB/dy,
%          B = g (alpha T - beta S) with the model's alpha and beta (sweep
%          metadata front_alpha/front_beta), w terms dropped (hydrostatic),
%          normalised by N_inf^2 f as in their Fig. 5, with N_inf^2 the mean
%          dB/dz at this depth in the south inflow strip, so ambient water
%          is 1. It is the PV of the MEAN flow (the output has no 3D PV), so
%          it is smooth by construction; theirs is a filtered snapshot.
%          SIGN: their headland is on the right of the flow, so the boundary
%          layer it sheds is anticyclonic, q < 0. Ours is on the left: the
%          shed shear layer is cyclonic and q > 1 marks it. q < 0 is where
%          centrifugal/symmetric instability is possible; q ~ 0 can also be
%          bottom-mixed water (dB/dz -> 0).
%
% runs: a 1-D cell of runs, or an N x 2 cell of {with shoal, cape only}
% pairs (columns then go pair by pair). Labels, folders, cluster/label, or
% full paths, as in cape_transport.
%   eke_pv({'DSE_v0050_shoal', 'DSE_v0050_cape'; 'DSE_v0075_shoal', 'DSE_v0075_cape'})
%
% Options:
%   'root'      sweep_output root (default: derecho scratch, or ../sweep_output)
%   'z'         depth of the section, m (default -12)
%   'windows'   number of averaging windows at the end of the run (default 1)
%   'pv_clim'   PV colour limit, +-, in units of N_inf^2 f (default 4, theirs)
%   'eke_clim'  log10 EKE colour limits (default [-5 -2.5])
%   'strip'     inflow/outflow strip width at each y end, km (default 20)
%   'name'      figure name (default: the run labels joined)
%
% Returns a table, one row per run (prints it too), and writes
% animations/eke_pv_<name>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'z', -12);
addParameter(ip, 'windows', 1);
addParameter(ip, 'pv_clim', 4);
addParameter(ip, 'eke_clim', [-5 -2.5]);
addParameter(ip, 'strip', 20);
addParameter(ip, 'name', '');
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if isvector(runs) && size(runs, 2) ~= 2, runs = runs(:); end
rr = runs';  rr = rr(:);                    % pair by pair: shoal, cape, ...
n = numel(rr);

R = cell(n, 1);
for k = 1:n
    R{k} = one_run_(find_run_(rr{k}, o.root), o);
end

% ── table ────────────────────────────────────────────────────────────────
lab = cellfun(@(r) r.label, R, 'UniformOutput', false);
col = @(f) cellfun(f, R);
T = table(col(@(r) r.z), col(@(r) r.days(1)), col(@(r) r.days(2)), col(@(r) r.N2), ...
          col(@(r) r.qmin), col(@(r) r.qneg), col(@(r) r.qhi), col(@(r) r.EKEmean), ...
          'RowNames', matlab.lang.makeUniqueStrings(lab), 'VariableNames', {'z', 'day0', 'day1', 'N2_inf', 'q_min', 'frac_q_neg', 'frac_q_gt2', 'EKE_mean'});
fprintf('\nSections at z = %.1f m, y = %g km to Ly - %g km\n', R{1}.z, o.strip, o.strip);
fprintf('%-24s %10s %9s %9s %9s %10s\n', 'run', 'N_inf^2', 'min q', 'q<0', 'q>2', 'mean EKE');
fprintf('%s\n', repmat('-', 1, 76));
for k = 1:n
    r = R{k};
    fprintf('%-24s %10.2e %9.2f %8.1f%% %8.1f%% %10.2e\n', r.label, r.N2, r.qmin, 100 * r.qneg, 100 * r.qhi, r.EKEmean);
end
fprintf(['q in units of N_inf^2 f (ambient = 1). q<0, q>2: share of the wet section between the strips.\n' ...
         'mean EKE: over the same wet section, m^2/s^2.\n\n']);

% ── figure ───────────────────────────────────────────────────────────────
% One inner layout per row, each with its colour bar in its own east tile,
% so every map is the same size.
f = figure('Color', 'w', 'Position', [50 50 380 * n + 160, 1150], 'Visible', 'off');
outer = tiledlayout(f, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
rows = {struct('key', 'logE', 'clim', o.eke_clim, 'cmap', seq_(), ...
               'cb', 'log_{10} EKE (m^2 s^{-2})', ...
               'ttl', sprintf('EKE, last %d averaging window(s)', o.windows)), ...
        struct('key', 'qn', 'clim', [-1 1] * o.pv_clim, 'cmap', diverging_(), ...
               'cb', 'q / (N_\infty^2 f)', ...
               'ttl', 'Ertel PV of the time-mean flow')};
for row = 1:2
    s = rows{row};
    inner = tiledlayout(outer, 1, n, 'TileSpacing', 'compact', 'Padding', 'none');
    inner.Layout.Tile = row;
    for k = 1:n
        r = R{k};
        ax = nexttile(inner);
        Z = r.(s.key); Z(~r.wet) = NaN;
        pcolor(ax, r.xk, r.yk, Z'); shading(ax, 'flat');
        colormap(ax, s.cmap); clim(ax, s.clim);
        hold(ax, 'on');
        contour(ax, r.xk, r.yk, double(r.wet'), [0.5 0.5], 'k', 'LineWidth', 1);
        if r.ew > 0
            xline(ax, (r.Lx - r.ew) / 1e3, ':', 'Color', [0.3 0.3 0.3], 'LineWidth', 1);
        end
        set(ax, 'Color', [0.75 0.75 0.75], 'Layer', 'top', 'TickDir', 'out');
        axis(ax, 'equal');
        xlim(ax, [r.xk(1) r.xk(end)]); ylim(ax, [o.strip, r.Ly / 1e3 - o.strip]);
        xlabel(ax, 'x (km, offshore)');
        if k == 1, ylabel(ax, 'y (km)'); else, ax.YTickLabel = []; end
        if row == 1
            title(ax, sprintf('%s\ndays %.0f-%.0f', r.label, r.days), 'Interpreter', 'none');
        end
    end
    cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = s.cb;
    title(inner, s.ttl, 'FontWeight', 'bold');
end
title(outer, sprintf('Sections at z = %.0f m (grey: land and the shoal crest; dotted: inner edge of the east nudging strip)', ...
      R{1}.z), 'FontWeight', 'bold');

if isempty(o.name)
    o.name = strjoin(lab', '__');
    if numel(o.name) > 120, o.name = o.name(1:120); end
end
outdir = fullfile(here, '..', 'animations');
if ~isfolder(outdir), mkdir(outdir); end
png = fullfile(outdir, ['eke_pv_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_run_(d, o)
G = 9.80665;
f0 = 2 * 7.292115e-5 * sind(35.2480);
[~, folder] = fileparts(d);
favg = dir(fullfile(d, 'time_avg_3d_*.nc'));
fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(favg) || isempty(fmeta)
    error('eke_pv: %s needs time_avg_3d_*.nc and sweep_metadata_*.nc', d);
end
favg = fullfile(d, favg(1).name);
fm = fullfile(d, fmeta(1).name);
r.label = regexprep(folder, '^sweep_\d+_', '');
alpha = gatt_(fm, 'front_alpha', 1.67e-4);
beta  = gatt_(fm, 'front_beta', 7.80e-4);
r.ew  = gatt_(fm, 'east_sponge_width', 0);

x = double(rd_(favg, {'x_caa', 'xC', 'xc'}));
y = double(rd_(favg, {'y_aca', 'yC', 'yc'}));
z = double(rd_(favg, {'z_aac', 'zC', 'zc'}));
dx = x(2) - x(1); dy = y(2) - y(1); dz = z(2) - z(1);
nx = numel(x); ny = numel(y); nz = numel(z);
r.Lx = gatt_(fm, 'Lx', max(x) + dx / 2);
r.Ly = gatt_(fm, 'Ly', max(y) + dy / 2);
ta = double(ncread(favg, 'time'));
real_ = find(ta > 0);                       % the first record is the t = 0 placeholder
use = real_(max(1, end - o.windows + 1):end);
win = ta(2) - ta(1); if ta(1) > 0, win = ta(1); end
r.days = [(ta(use(1)) - win) / 86400, ta(use(end)) / 86400];

[~, k] = min(abs(z - o.z));
ks = max(1, k - 1):min(nz, k + 1);
kc = find(ks == k);
r.z = z(k);
nm = @(c) pick_(favg, c);
    function a = slab(names)
        a = zeros(nx, ny, numel(ks));
        v = nm(names);
        for t = use(:)'
            a = a + double(ncread(favg, v, [1 1 ks(1) t], [nx ny numel(ks) 1])) / numel(use);
        end
    end
U = slab({'u_c', 'u'}); V = slab({'v_c', 'v'}); W = slab({'w_c', 'w'});
Tm = slab({'T'}); S = slab({'S'});
uu = slab({'uu'}); vv = slab({'vv'}); ww = slab({'ww'});
wet = isfinite(S) & S > 1;                  % immersed cells: zero salinity
B = G * (alpha * Tm - beta * S);
Vx = deriv_(V, 1, dx, wet); Uy = deriv_(U, 2, dy, wet);
Uz = deriv_(U, 3, dz, wet); Vz = deriv_(V, 3, dz, wet); Bz = deriv_(B, 3, dz, wet);
Bx = deriv_(B, 1, dx, wet); By = deriv_(B, 2, dy, wet);
q = (f0 + Vx - Uy) .* Bz - Vz .* Bx + Uz .* By;
EKE = 0.5 * ((uu - U.^2) + (vv - V.^2) + (ww - W.^2));

r.wet = wet(:, :, kc) & isfinite(q(:, :, kc));
s = o.strip * 1e3;
inflow = r.wet & (y(:)' < s);
Bz2 = Bz(:, :, kc);
r.N2 = mean(Bz2(inflow), 'omitnan');
r.qn = q(:, :, kc) / (r.N2 * f0);
E2 = max(EKE(:, :, kc), 1e-12);
r.logE = log10(E2);
band = r.wet & (y(:)' >= s) & (y(:)' <= r.Ly - s);
r.qmin = min(r.qn(band));
r.qneg = mean(r.qn(band) < 0);
r.qhi = mean(r.qn(band) > 2);
r.EKEmean = mean(E2(band));
r.xk = x(:) / 1e3; r.yk = y(:) / 1e3;
end

function d = deriv_(a, dim, h, wet)
% centred difference along dim, one-sided next to dry cells, NaN where the
% cell is dry or has no wet neighbour
perm = [dim, setdiff(1:3, dim)];
a = permute(a, perm); w = permute(wet, perm);
m = size(a, 1);
ap = a([2:m m], :, :); am = a([1 1:m-1], :, :);
wp = w([2:m m], :, :); wm = w([1 1:m-1], :, :);
wp(m, :, :) = false; wm(1, :, :) = false;
d = NaN(size(a));
c = w & wp & wm;  d(c) = (ap(c) - am(c)) / (2 * h);
c = w & wp & ~wm; d(c) = (ap(c) - a(c)) / h;
c = w & ~wp & wm; d(c) = (a(c) - am(c)) / h;
d = ipermute(d, perm);
end

function cm = diverging_()
% blue <-> gray <-> red, equal steps per arm (as in cape_transport)
blue = double([0x17 0x57 0xac]) / 255; mid = double([0xef 0xef 0xef]) / 255; red = double([0xb5 0x2a 0x2b]) / 255;
n = 128; s = linspace(0, 1, n)';
cm = [blue + (mid - blue) .* s; mid + (red - mid) .* s(2:end)];
end

function cm = seq_()
% cmocean thermal when it is on the path (as in eke_map), else parula
if exist('cmocean', 'file') == 2, cm = cmocean('thermal'); else, cm = parula(256); end
end

function d = find_run_(name, root)
% A full path, a path under root, or a label matched against run folders at
% any depth under root (sweep_NNN_<label>, or any folder name containing it).
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));
    c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]);
c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c)
    error('eke_pv: no run folder matching "%s" under %s', name, root);
elseif numel(c) > 1
    fprintf('Several folders match "%s":\n', name);
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('eke_pv: "%s" is ambiguous; pass cluster/run or a full path', name);
end
d = fullfile(c.folder, c.name);
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name);
    if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function n = pick_(f, names)
info = ncinfo(f);
have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('eke_pv: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try
        d = ncread(f, names{k}); return;
    catch
    end
end
if nargin > 2, d = default; return; end
error('eke_pv: none of {%s} in %s', strjoin(names, ', '), f);
end
