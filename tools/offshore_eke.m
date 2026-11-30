function T = offshore_eke(runs, varargin)
% T = offshore_eke(runs, ...)
%
% Is the offshore eddy field spin-up, shoal export, or background? For each
% run, from the 6-hourly surface slice top_*.nc (u_c, v_c, Ro), downstream of
% the shoal (y from shoal_y0 + 10 km to Ly - strip), over the wet cells of
% two boxes:
%   offshore  x 55-75 km  seaward of the separated jet, inshore of the east
%                         nudging strip (x > 80 km in the DSE runs)
%   wake      x  0-40 km  between the coast and the jet: the shoal/cape wake
% per snapshot, the box means of
%   KE      (u^2 + v^2) / 2
%   EKE     (u'^2 + v'^2) / 2, u' = u minus its centred 'runmean' running
%           mean at that point (movmean, ends shrunk), so a slowly drifting
%           mean does not count as eddies
%   Ro_rms  sqrt(<Ro^2>), what makes the Ro panel look busy
% and, over the full x range of the same y band, the y-mean EKE at each x,
% time-averaged over an early (10-30 % of the run) and a late (last 40 %,
% less the half window the running mean truncates) window.
%
% READING IT, for each {with shoal, cape only} pair:
%   offshore EKE falls by > 2x from early to late  -> spin-up transient
%   late offshore EKE shoal/cape > ~1.5            -> the shoal exports it
%   shoal ~ cape                                   -> cape/background, which
%                                                     the pair difference removes
% The thresholds are rough; look at the figure.
%
% runs: an N x 2 cell of {with shoal, cape only} pairs, or a 1-D cell of
% single runs. Labels, folders, cluster/label, or full paths, as in
% cape_transport.
%   offshore_eke({'DSE_v0050_shoal', 'DSE_v0050_cape'; 'DSE_v0075_shoal', 'DSE_v0075_cape'})
%
% Options:
%   'root'        sweep_output root (default: derecho scratch, or ../sweep_output)
%   'offshore_x'  offshore box, km (default [55 75])
%   'wake_x'      wake box, km (default [0 40])
%   'runmean'     running-mean window, days (default 10)
%   'strip'       outflow strip width at the north end, km (default 20)
%   'name'        figure name (default: the run labels joined)
%
% Returns a table, one row per run (prints it and the pair verdicts), and
% writes animations/offshore_eke_<name>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'offshore_x', [55 75]);
addParameter(ip, 'wake_x', [0 40]);
addParameter(ip, 'runmean', 10);
addParameter(ip, 'strip', 20);
addParameter(ip, 'name', '');
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if isvector(runs) && size(runs, 2) ~= 2, runs = runs(:); end
paired = size(runs, 2) == 2;
np = size(runs, 1);

R = cell(size(runs));
for k = 1:numel(runs)
    R{k} = one_run_(find_run_(runs{k}, o.root), o);
end

% ── table ────────────────────────────────────────────────────────────────
rr = R';  rr = rr(:);
lab = cellfun(@(r) r.label, rr, 'UniformOutput', false);
col = @(f) cellfun(f, rr);
T = table(col(@(r) r.oe), col(@(r) r.ol), col(@(r) r.ol / r.oe), col(@(r) mean(r.off.Ro_rms(r.late))), ...
          col(@(r) r.we), col(@(r) r.wl), col(@(r) r.wl / r.we), col(@(r) r.ol / r.wl), ...
          'RowNames', matlab.lang.makeUniqueStrings(lab), ...
          'VariableNames', {'off_early', 'off_late', 'off_ratio', 'Ro_rms_late', 'wake_early', 'wake_late', ...
                            'wake_ratio', 'off_over_wake'});
fprintf('\nBoxes: offshore x %g-%g km, wake x %g-%g km; y shoal_y0 + 10 km to Ly - %g km\n', ...
        o.offshore_x, o.wake_x, o.strip);
fprintf('EKE in 1e-4 m^2/s^2; early = 10-30 %% of the run, late = last 40 %%\n\n');
fprintf('%-24s %9s %9s %7s %8s | %9s %9s %7s | %8s\n', 'run', 'off early', 'off late', 'late/e', 'Ro_rms', ...
        'wake ear', 'wake late', 'late/e', 'off/wake');
fprintf('%s\n', repmat('-', 1, 104));
for k = 1:numel(rr)
    r = rr{k};
    fprintf('%-24s %9.2f %9.2f %7.2f %8.3f | %9.2f %9.2f %7.2f | %8.2f\n', r.label, 1e4 * r.oe, 1e4 * r.ol, ...
            r.ol / r.oe, mean(r.off.Ro_rms(r.late)), 1e4 * r.we, 1e4 * r.wl, r.wl / r.we, r.ol / r.wl);
end
if paired
    fprintf('\n');
    for p = 1:np
        a = R{p, 1}; b = R{p, 2};
        ratio = a.ol / b.ol; decay = a.ol / a.oe;
        if decay < 0.5, trend = 'decaying (spin-up transient)';
        elseif decay > 1.5, trend = 'growing';
        else, trend = 'steady'; end
        if decay < 0.5, verdict = trend;
        elseif ratio > 1.5, verdict = [trend ', shoal > cape: shoal export'];
        elseif ratio < 1 / 1.5, verdict = [trend ', cape > shoal'];
        else, verdict = [trend ', shoal ~ cape: background']; end
        fprintf('%-24s late offshore EKE shoal/cape = %.2f, late/early = %.2f  -> %s\n', a.label, ratio, decay, verdict);
    end
end
fprintf('\n');

% ── figure ───────────────────────────────────────────────────────────────
% One colour per pair (fixed order), solid = with shoal, dashed = cape only.
pal = double([0x25 0x7d 0xe0; 0xf4 0x72 0x30; 0x00 0xb8 0x94; 0xf2 0xa6 0x00; ...
              0xee 0x7f 0xac; 0x00 0x8a 0x17; 0x6a 0x4c 0xe2; 0xec 0x46 0x47]) / 255;
if np > size(pal, 1), error('offshore_eke: at most %d pairs per figure', size(pal, 1)); end
ink2 = [0.4 0.4 0.4];
sty = {'-', '--'};
legtxt = {'with shoal', 'cape only'};
f = figure('Color', 'w', 'Position', [50 50 1700 1000], 'Visible', 'off');
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); prep_(ax, 'day');
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.t, r.off.EKE, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'DisplayName', r.label);
    end
end
ylabel(ax, 'EKE (m^2 s^{-2})');
title(ax, sprintf('offshore box EKE (x %g-%g km)', o.offshore_x));
legend(ax, 'Location', 'best', 'Interpreter', 'none');

ax = nexttile(tl); prep_(ax, 'day');
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.t, r.off.Ro_rms, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
    end
end
ylabel(ax, 'Ro_{rms}');
title(ax, 'offshore box rms Rossby number');
if paired, add_style_key_(ax, sty, legtxt, ink2); end

ax = nexttile(tl); prep_(ax, 'day');
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.t, r.wake.EKE, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
    end
end
ylabel(ax, 'EKE (m^2 s^{-2})');
title(ax, sprintf('wake box EKE (x %g-%g km)', o.wake_x));
if paired, add_style_key_(ax, sty, legtxt, ink2); end

ax = nexttile(tl); prep_(ax, 'x (km, offshore)');
xregion(ax, o.wake_x(1), o.wake_x(2), 'FaceColor', [0.85 0.85 0.85], 'HandleVisibility', 'off');
xregion(ax, o.offshore_x(1), o.offshore_x(2), 'FaceColor', [0.85 0.85 0.85], 'HandleVisibility', 'off');
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.xk, r.prof_late, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
        plot(ax, r.xk, r.prof_early, sty{s}, 'Color', [pal(p,:) 0.35], 'LineWidth', 1, 'HandleVisibility', 'off');
        if r.ew > 0
            xline(ax, (r.Lx - r.ew) / 1e3, ':', 'Color', ink2, 'HandleVisibility', 'off');
        end
    end
end
set(ax, 'YScale', 'log');
yl = ylim(ax); ylim(ax, [max(yl(1), 1e-7), yl(2)]);   % cells at the coast can hold ~0
ylabel(ax, 'EKE (m^2 s^{-2})');
title(ax, 'y-mean EKE across shore: late (thick), early (thin); shaded: the boxes; dotted: east strip');
if paired, add_style_key_(ax, sty, legtxt, ink2); end

if isempty(o.name)
    o.name = strjoin(cellfun(@(r) r.label, R(:, 1)', 'UniformOutput', false), '__');
    if numel(o.name) > 120, o.name = o.name(1:120); end
end
title(tl, sprintf('Offshore vs wake eddy energy, surface, y = shoal_y0 + 10 km to Ly - %g km (running mean %g d)', ...
      o.strip, o.runmean), 'FontWeight', 'bold', 'Interpreter', 'none');
outdir = fullfile(here, '..', 'animations');
if ~isfolder(outdir), mkdir(outdir); end
png = fullfile(outdir, ['offshore_eke_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_run_(d, o)
[~, folder] = fileparts(d);
ftop = dir(fullfile(d, 'top_*.nc'));
fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(ftop) || isempty(fmeta)
    error('offshore_eke: %s needs top_*.nc and sweep_metadata_*.nc', d);
end
ftop = fullfile(d, ftop(1).name);
fm = fullfile(d, fmeta(1).name);
r.label = regexprep(folder, '^sweep_\d+_', '');

x = double(rd_(ftop, {'x_caa', 'xC', 'xc'}));
y = double(rd_(ftop, {'y_aca', 'yC', 'yc'}));
r.t = double(ncread(ftop, 'time')) / 86400;
nt = numel(r.t);
r.Ly = gatt_(fm, 'Ly', max(y) + (y(2) - y(1)) / 2);
y0 = gatt_(fm, 'shoal_y0', r.Ly / 2);
r.Lx = gatt_(fm, 'Lx', max(x) + (x(2) - x(1)) / 2);
r.ew = gatt_(fm, 'east_sponge_width', 0);
w = max(1, round(o.runmean / (r.t(2) - r.t(1))));

jj = find(y >= y0 + 10e3 & y <= r.Ly - o.strip * 1e3);
sel = @(xb) find(x >= xb(1) * 1e3 & x <= xb(2) * 1e3);
r.off = box_series_(ftop, sel(o.offshore_x), jj, w);
r.wake = box_series_(ftop, sel(o.wake_x), jj, w);
r.early = max(1, round(0.1 * nt)):round(0.3 * nt);
r.late = round(0.6 * nt):nt - floor(w / 2);       % the running mean is truncated in the last w/2
r.oe = mean(r.off.EKE(r.early)); r.ol = mean(r.off.EKE(r.late));
r.we = mean(r.wake.EKE(r.early)); r.wl = mean(r.wake.EKE(r.late));

% y-mean EKE across shore, in x chunks
nx = numel(x);
r.prof_early = NaN(nx, 1); r.prof_late = NaN(nx, 1);
for i0 = 1:32:nx
    ii = i0:min(nx, i0 + 31);
    [~, E, ~, wet] = slab_(ftop, ii, jj, w);
    for c = 1:numel(ii)
        m = wet(c, :);
        if ~any(m), continue; end
        e = squeeze(mean(E(c, m, :), 2));
        r.prof_early(ii(c)) = mean(e(r.early));
        r.prof_late(ii(c)) = mean(e(r.late));
    end
end
r.xk = x(:) / 1e3;
fprintf('%-24s %s  (%d records, %.0f d, running mean %d records)\n', r.label, d, nt, r.t(end), w);
end

function s = box_series_(f, ii, jj, w)
[KE, E, Ro2, wet] = slab_(f, ii, jj, w);
wm = @(a) squeeze(sum(a .* wet, [1 2])) / nnz(wet);
s.KE = wm(KE); s.EKE = wm(E); s.Ro_rms = sqrt(wm(Ro2));
end

function [KE, EKE, Ro2, wet] = slab_(f, ii, jj, w)
rdv = @(v) squeeze(double(ncread(f, v, [ii(1) jj(1) 1 1], [numel(ii) numel(jj) 1 Inf])));
u = rdv('u_c'); v = rdv('v_c'); Ro = rdv('Ro');
if isvector(u)                                   % a single column or row: keep (x, y, t)
    u = reshape(u, numel(ii), numel(jj), []); v = reshape(v, numel(ii), numel(jj), []);
    Ro = reshape(Ro, numel(ii), numel(jj), []);
end
wet = any(u ~= 0 | v ~= 0, 3);                   % immersed cells hold exactly zero velocity
KE = (u.^2 + v.^2) / 2;
up = u - movmean(u, w, 3, 'Endpoints', 'shrink');
vp = v - movmean(v, w, 3, 'Endpoints', 'shrink');
EKE = (up.^2 + vp.^2) / 2;
Ro2 = Ro.^2;
end

function prep_(ax, xl)
hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', [0.4 0.4 0.4], 'YColor', [0.4 0.4 0.4]);
xlabel(ax, xl);
end

function add_style_key_(ax, sty, txt, ink)
% line-style key (identity by pair colour is in the first panel's legend)
h = gobjects(1, numel(sty));
for s = 1:numel(sty)
    h(s) = plot(ax, NaN, NaN, sty{s}, 'Color', ink, 'LineWidth', 2, 'DisplayName', txt{s});
end
legend(ax, h, 'Location', 'best');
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
    error('offshore_eke: no run folder matching "%s" under %s', name, root);
elseif numel(c) > 1
    fprintf('Several folders match "%s":\n', name);
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('offshore_eke: "%s" is ambiguous; pass cluster/run or a full path', name);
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

function d = rd_(f, names, default)
for k = 1:numel(names)
    try
        d = ncread(f, names{k}); return;
    catch
    end
end
if nargin > 2, d = default; return; end
error('offshore_eke: none of {%s} in %s', strjoin(names, ', '), f);
end
