function T = cape_dye_export(runs, varargin)
% T = cape_dye_export(runs, ...)
%
% Where does SHELF WATER go? The cape_dye runs (cape_dye = true: every DSX,
% DSV and DSE run) carry a passive dye = 1 in the water supplied inshore of
% the shelf break at the south inflow (0 offshore and at the east
% boundary). Volume transport through a line counts water that crosses and
% comes back; the dye says which water it is. This reads the gate output of
% src/cape_dye_output.jl (5-day means) and the dye storage snapshots:
%
%   cape_south.nc   y = Ls        v, v*dye           shelf water IN
%   cape_shelf.nc   x = jet_xs    u, dye, u*dye      the shelf break (47 km)
%   cape_outer.nc   x = jet_xs + 10 km               does it stay off?
%   cape_north.nc   y = Ly - Ls   v, v*dye           where it LEAVES the domain
%   cape_storage.nc dye column (snapshots)          storage change
%
% Per run, over the last 'last' days (default 30):
%   D_in        dye flux in at the south gate, inshore of the shelf break
%               (m^3/s of shelf water: the supply)
%   F_shelf     net dye flux across the shelf break, split into the steady
%               part (U * DYE of the window means) and the eddy part (the
%               rest, <u'dye'>); and per zone along the coast as in
%               cape_transport (upstream, cape S, cape N, lee)
%   F_out       gross: the y-integral of the depth-integrated dye flux where
%               it is offshore (> 0)
%   F_outer     the same net flux 10 km farther offshore
%   D_north_off dye leaving through the north gate OFFSHORE of the shelf
%               break: shelf water that left the shelf and stayed off it as
%               far as the end of the domain. The export.
%   D_north_on  dye leaving through the north gate on the shelf
%   E           D_north_off / D_in, the share of the shelf water exported
%   resid       dye budget of the shelf box (x < jet_xs, Ls < y < Ly - Ls):
%               D_in - D_north_on - F_shelf - d/dt(storage); ~0 if the
%               gates close the box
%
% runs: an N x 2 cell of {with shoal, cape only} pairs, or a 1-D cell of
% single runs. Labels, folders, cluster/label, or full paths, as in
% cape_transport.
%   cape_dye_export({'DSE_v0050_shoal', 'DSE_v0050_cape'; 'DSE_v0075_shoal', 'DSE_v0075_cape'})
%
% Options:
%   'root'    sweep_output root (default: derecho scratch, or ../sweep_output)
%   'last'    days at the end averaged (default 30)
%   'name'    figure name (default: the run labels joined)
%
% Returns a table, one row per run. Prints it and the pair differences;
% writes animations/cape_dye_export_<name>.png and, per pair, a map of the
% dye column, animations/cape_dye_export_map_<label>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'last', 30);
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
zn = {'upstream', 'cape S', 'cape N', 'lee'};
lab = cellfun(@(r) r.label, rr, 'UniformOutput', false);
col = @(f) cellfun(f, rr);
T = table(col(@(r) r.v0), col(@(r) r.Din / 1e3), col(@(r) r.Fshelf / 1e3), col(@(r) r.Fshelf_eddy / 1e3), ...
          col(@(r) r.Fout / 1e3), col(@(r) r.Fouter / 1e3), col(@(r) r.Dnorth_off / 1e3), col(@(r) r.Dnorth_on / 1e3), ...
          col(@(r) r.E), col(@(r) r.Fz(1) / 1e3), col(@(r) r.Fz(2) / 1e3), col(@(r) r.Fz(3) / 1e3), col(@(r) r.Fz(4) / 1e3), ...
          col(@(r) r.resid / 1e3), ...
          'RowNames', matlab.lang.makeUniqueStrings(lab), ...
          'VariableNames', {'v0', 'D_in', 'F_shelf', 'F_shelf_eddy', 'F_out', 'F_outer', 'D_north_off', 'D_north_on', ...
                            'E', 'F_upstream', 'F_capeS', 'F_capeN', 'F_lee', 'resid'});

r1 = rr{1};
fprintf('\nShelf-water dye, last %g days. Gates: shelf break x = %.1f km, outer x = %.1f km, south y = %.0f km, north y = %.0f km\n', ...
        o.last, r1.xs / 1e3, r1.xo / 1e3, r1.ys / 1e3, r1.yn / 1e3);
fprintf('%-24s %5s %8s | %8s %8s %8s %8s | %8s %8s %7s | %8s %8s %8s %8s | %7s\n', 'run', 'v0', 'D_in', ...
        'F_shelf', 'eddy', 'F_out', 'F_outer', 'N_off', 'N_on', 'E', zn{:}, 'resid');
fprintf('%s\n', repmat('-', 1, 158));
for k = 1:numel(rr)
    r = rr{k};
    fprintf('%-24s %5.3f %8.2f | %8.3f %8.3f %8.3f %8.3f | %8.3f %8.3f %6.1f%% | %8.3f %8.3f %8.3f %8.3f | %7.3f\n', ...
            r.label, r.v0, r.Din / 1e3, r.Fshelf / 1e3, r.Fshelf_eddy / 1e3, r.Fout / 1e3, r.Fouter / 1e3, ...
            r.Dnorth_off / 1e3, r.Dnorth_on / 1e3, 100 * r.E, r.Fz / 1e3, r.resid / 1e3);
end
fprintf(['\nDye fluxes in mSv of shelf water (1e3 m^3/s), + offshore. D_in: shelf water in at the south gate.\n' ...
         'F_shelf: net across the shelf break (eddy: the <u''dye''> part); F_out: its gross offshore part; F_outer: net 10 km\n' ...
         'farther out. N_off / N_on: dye leaving through the north gate offshore of / on the shelf. E = N_off / D_in: the\n' ...
         'share of the shelf water exported. Zones (km): upstream %g-%g, cape S %g-%g, cape N %g-%g, lee %g-%g.\n' ...
         'resid: D_in - N_on - F_shelf - storage change, the shelf box''s dye budget (should be ~0).\n'], ...
        r1.zones([1 2 2 3 3 4 4 5]) / 1e3);
yn = cellfun(@(r) r.zones(end), rr);
if any(abs(yn - yn(1)) > 1)
    fprintf('NOTE: the runs differ in length. Each uses its own north gate and lee zone (85 km to the gate):\n');
    for k = 1:numel(rr), fprintf('    %-24s north gate y = %.0f km\n', rr{k}.label, rr{k}.zones(end) / 1e3); end
    fprintf('    Compare E and the lee zone across runs of different length with care.\n');
end

if paired
    fprintf('\nShoal contribution = (cape + shoal) - (cape only)\n');
    fprintf('%-24s %8s %8s %8s %8s %8s %8s | %8s %8s %8s %8s\n', 'pair', 'dF_shelf', 'd eddy', 'dF_out', 'dF_outer', ...
            'dN_off', 'dE', zn{:});
    fprintf('%s\n', repmat('-', 1, 115));
    for p = 1:np
        a = R{p, 1}; b = R{p, 2};
        fprintf('%-24s %8.3f %8.3f %8.3f %8.3f %8.3f %7.1f%% | %8.3f %8.3f %8.3f %8.3f\n', a.label, ...
                (a.Fshelf - b.Fshelf) / 1e3, (a.Fshelf_eddy - b.Fshelf_eddy) / 1e3, (a.Fout - b.Fout) / 1e3, ...
                (a.Fouter - b.Fouter) / 1e3, (a.Dnorth_off - b.Dnorth_off) / 1e3, 100 * (a.E - b.E), (a.Fz - b.Fz) / 1e3);
    end
    fprintf('dE: the shoal''s change to the exported share of the shelf water, in percentage points.\n\n');
end

% ── summary figure ───────────────────────────────────────────────────────
pal = double([0x25 0x7d 0xe0; 0xf4 0x72 0x30; 0x00 0xb8 0x94; 0xf2 0xa6 0x00; ...
              0xee 0x7f 0xac; 0x00 0x8a 0x17; 0x6a 0x4c 0xe2; 0xec 0x46 0x47]) / 255;
if np > size(pal, 1), error('cape_dye_export: at most %d pairs per figure', size(pal, 1)); end
ink2 = [0.4 0.4 0.4];
sty = {'-', '--'};
legtxt = {'with shoal', 'cape only'};
f = figure('Color', 'w', 'Position', [50 50 2100 1000], 'Visible', 'off');
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); prep_y_(ax, r1);
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.yk, r.qshelf, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'DisplayName', r.label);
    end
end
yline(ax, 0, 'Color', ink2, 'HandleVisibility', 'off');
ylabel(ax, '\int u\cdotdye dz (m^2 s^{-1})');
title(ax, sprintf('shelf water across the shelf break, x = %.0f km (+ offshore)', r1.xs / 1e3));
legend(ax, 'Location', 'best', 'Interpreter', 'none');

ax = nexttile(tl); prep_y_(ax, r1);
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.yk, r.qouter, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
    end
end
yline(ax, 0, 'Color', ink2, 'HandleVisibility', 'off');
ylabel(ax, '\int u\cdotdye dz (m^2 s^{-1})');
title(ax, sprintf('... and 10 km farther out, x = %.0f km: does it stay off?', r1.xo / 1e3));
if paired, add_style_key_(ax, sty, legtxt, ink2); end

ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2);
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.xk, r.qnorth, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
    end
end
xline(ax, r1.xs / 1e3, '--', 'shelf break', 'Color', ink2, 'LabelVerticalAlignment', 'top', 'HandleVisibility', 'off');
xline(ax, r1.xo / 1e3, ':', 'outer', 'Color', ink2, 'LabelVerticalAlignment', 'top', 'HandleVisibility', 'off');
xlabel(ax, 'x (km, offshore)');
ylabel(ax, '\int v\cdotdye dz (m^2 s^{-1})');
title(ax, sprintf('where shelf water leaves: north gate, y = %.0f km', r1.yn / 1e3));
if paired, add_style_key_(ax, sty, legtxt, ink2); end

ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2);
bl = cellfun(@(r) r.label, R(:)', 'UniformOutput', false);
B = [cellfun(@(r) r.Fout / r.Din, R(:)'); cellfun(@(r) r.Fshelf / r.Din, R(:)'); ...
     cellfun(@(r) r.Fouter / r.Din, R(:)'); cellfun(@(r) r.E, R(:)')] * 100;
hb = bar(ax, 1:4, B, 'grouped', 'EdgeColor', 'w', 'LineWidth', 1.5);
for k = 1:numel(hb)
    [p, s] = ind2sub(size(R), k);
    hb(k).FaceColor = pal(p, :);
    if s == 2, hb(k).FaceAlpha = 0.45; end
    hb(k).DisplayName = bl{k};
end
yline(ax, 0, 'Color', ink2, 'HandleVisibility', 'off');
set(ax, 'XTick', 1:4, 'XTickLabel', {'gross out, shelf break', 'net, shelf break', 'net, outer line', 'exported (north, off shelf)'});
ylabel(ax, '% of the shelf water supplied (D_{in})');
title(ax, 'shelf water budget (faded: cape only)');
legend(ax, 'Location', 'best', 'Interpreter', 'none');

if isempty(o.name)
    o.name = strjoin(cellfun(@(r) r.label, R(:, 1)', 'UniformOutput', false), '__');
    if numel(o.name) > 120, o.name = o.name(1:120); end
end
title(tl, sprintf('Where shelf water goes: passive dye, last %g days', o.last), 'FontWeight', 'bold');
outdir = fullfile(here, '..', 'animations');
if ~isfolder(outdir), mkdir(outdir); end
png = fullfile(outdir, ['cape_dye_export_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);

if paired
    for p = 1:np
        map_pair_(R{p,1}, R{p,2}, o, outdir);
    end
end
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_run_(d, o)
[~, folder] = fileparts(d);
r.label = regexprep(folder, '^sweep_\d+_', '');
need = {'cape_south.nc', 'cape_shelf.nc', 'cape_outer.nc', 'cape_north.nc', 'cape_storage.nc'};
for k = 1:numel(need)
    if ~isfile(fullfile(d, need{k}))
        error('cape_dye_export: %s has no %s (not a cape_dye run?)', d, need{k});
    end
end
fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(fmeta), error('cape_dye_export: %s has no sweep_metadata_*.nc', d); end
fm = fullfile(d, fmeta(1).name);
r.v0 = gatt_(fm, 'v0', NaN);
r.Ly = gatt_(fm, 'Ly', NaN);
r.y0 = gatt_(fm, 'shoal_y0', r.Ly / 2);
b = gatt_(fm, 'cape_length', 0); if b <= 0, b = 2 * gatt_(fm, 'sigma', 4600); end

% the gates, 5-day means; the records used: windows ending in the last o.last days
G.south = gate_(fullfile(d, 'cape_south.nc'), 'x', {'v', 'vdye'});
G.north = gate_(fullfile(d, 'cape_north.nc'), 'x', {'v', 'vdye'});
G.shelf = gate_(fullfile(d, 'cape_shelf.nc'), 'y', {'u', 'dye', 'udye'});
G.outer = gate_(fullfile(d, 'cape_outer.nc'), 'y', {'u', 'dye', 'udye'});
t = G.shelf.t;
win = t(2) - t(1);
use = find(t > 0 & t >= t(end) - o.last * 86400 + 1);
if isempty(use), error('cape_dye_export: %s has no complete window in the last %g days', r.label, o.last); end
r.days = [(t(use(1)) - win) / 86400, t(use(end)) / 86400];
m = @(g, v) mean(g.(v)(:, :, use), 3);

r.xs = G.shelf.gate; r.xo = G.outer.gate; r.ys = G.south.gate; r.yn = G.north.gate;
r.zones = [r.ys, r.y0 - b, r.y0, r.y0 + b, r.yn];

% south and north gates: depth-integrated v*dye per x, then split at the shelf break
xg = G.south.s; dxg = xg(2) - xg(1);
qs = sum(m(G.south, 'vdye'), 2) * G.south.dz;           % m^2/s per x
qn = sum(m(G.north, 'vdye'), 2) * G.north.dz;
on = xg < r.xs;
r.Din = sum(qs(on)) * dxg;
r.Dnorth_on = sum(qn(on)) * dxg;
r.Dnorth_off = sum(qn(~on)) * dxg;
r.E = r.Dnorth_off / r.Din;
r.qnorth = qn; r.xk = xg / 1e3;

% cross-shelf gates, between the south and north gates
yg = G.shelf.s; dyg = yg(2) - yg(1);
in = yg > r.ys & yg < r.yn;
qtot = sum(m(G.shelf, 'udye'), 2) * G.shelf.dz;
qsteady = sum(m(G.shelf, 'u') .* m(G.shelf, 'dye'), 2) * G.shelf.dz;
r.Fshelf = sum(qtot(in)) * dyg;
r.Fshelf_eddy = r.Fshelf - sum(qsteady(in)) * dyg;
r.Fout = sum(max(qtot(in), 0)) * dyg;
r.Fz = zeros(1, 4);
for k = 1:4
    zk = yg >= r.zones(k) & yg < r.zones(k + 1);
    r.Fz(k) = sum(qtot(zk)) * dyg;
end
qo = sum(m(G.outer, 'udye'), 2) * G.outer.dz;
r.Fouter = sum(qo(in)) * dyg;
r.qshelf = qtot; r.qshelf(~in) = NaN;
r.qouter = qo; r.qouter(~in) = NaN;
r.yk = yg / 1e3;

% storage: dye column (snapshots every window) in the shelf box
fs = fullfile(d, 'cape_storage.nc');
xs_ = double(rd_(fs, {'x_caa'})); ys_ = double(rd_(fs, {'y_aca'}));
ts = double(ncread(fs, 'time'));
C = reshape(double(ncread(fs, 'dye_column')), numel(xs_), numel(ys_), []);
box_ = (xs_(:) < r.xs) & (ys_(:)' > r.ys) & (ys_(:)' < r.yn);
area = (xs_(2) - xs_(1)) * (ys_(2) - ys_(1));
[~, i0] = min(abs(ts - (t(use(1)) - win)));
[~, i1] = min(abs(ts - t(use(end))));
S0 = sum(C(:, :, i0) .* box_, 'all') * area; S1 = sum(C(:, :, i1) .* box_, 'all') * area;
dSdt = (S1 - S0) / max(ts(i1) - ts(i0), eps);
r.resid = r.Din - r.Dnorth_on - r.Fshelf - dSdt;
r.col = mean(C(:, :, i0:i1), 3);                        % dye column (m), mean over the snapshots
r.colx = xs_(:) / 1e3; r.coly = ys_(:) / 1e3;
E_ = reshape(double(ncread(fs, 'eta')), numel(xs_), numel(ys_), []);
r.wet = any(C ~= 0 | E_ ~= 0, 3);                       % eta is zeroed on land
end

function g = gate_(f, along, names)
% a gate slice: variables reshaped to (along, z, time), its coordinate, dz,
% the gate position (global attribute gate_m) and the record times
if strcmp(along, 'x'), g.s = double(rd_(f, {'x_caa'})); else, g.s = double(rd_(f, {'y_aca'})); end
z = double(rd_(f, {'z_aac'}));
g.dz = abs(z(2) - z(1));
g.t = double(ncread(f, 'time'));
g.gate = gatt_(f, 'gate_m', NaN);
for k = 1:numel(names)
    a = double(ncread(f, names{k}));
    a(~isfinite(a)) = 0;
    g.(names{k}) = reshape(a, numel(g.s), numel(z), []);
end
end

function map_pair_(a, b, o, outdir)
f = figure('Color', 'w', 'Position', [50 50 1800 800], 'Visible', 'off');
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
C = {a.col, b.col, a.col - b.col};
ttl = {[a.label ': with shoal'], [b.label ': cape only'], 'difference (shoal contribution)'};
c12 = max(prctile([a.col(a.wet); b.col(b.wet)], 99), eps);
c3 = max(prctile(abs(C{3}(a.wet)), 99), eps);
lim = {[0 c12], [0 c12], [-1 1] * c3};
cmaps = {seq_(), seq_(), diverging_()};
for k = 1:3
    ax = nexttile(tl);
    Z = C{k}; Z(~a.wet) = NaN;
    pcolor(ax, a.colx, a.coly, Z'); shading(ax, 'flat');
    colormap(ax, cmaps{k}); clim(ax, lim{k});
    hold(ax, 'on');
    contour(ax, a.colx, a.coly, double(a.wet'), [0.5 0.5], 'k', 'LineWidth', 1);
    xline(ax, a.xs / 1e3, '--', 'Color', [0.2 0.2 0.2], 'LineWidth', 1.2);
    xline(ax, a.xo / 1e3, ':', 'Color', [0.2 0.2 0.2], 'LineWidth', 1.2);
    yline(ax, [a.ys, a.yn] / 1e3, ':', 'Color', [0.4 0.4 0.4]);
    set(ax, 'Color', [0.75 0.75 0.75], 'Layer', 'top');
    axis(ax, 'equal', 'tight');
    xlabel(ax, 'x (km, offshore)'); ylabel(ax, 'y (km)');
    title(ax, ttl{k}, 'Interpreter', 'none');
    cb = colorbar(ax); cb.Label.String = '\int dye dz (m): metres of shelf water in the column';
end
title(tl, sprintf('Shelf-water dye column, days %.0f-%.0f (dashed: shelf break; dotted: outer line and the south/north gates)', ...
      a.days), 'FontWeight', 'bold');
png = fullfile(outdir, ['cape_dye_export_map_' a.label '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

function prep_y_(ax, r)
hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', [0.4 0.4 0.4], 'YColor', [0.4 0.4 0.4]);
xlim(ax, [r.ys, r.yn] / 1e3);
for zb = r.zones(2:4)
    xline(ax, zb / 1e3, ':', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
end
xline(ax, r.y0 / 1e3, '-', 'cape tip', 'Color', [0.6 0.6 0.6], 'LabelVerticalAlignment', 'bottom', ...
      'HandleVisibility', 'off');
xlabel(ax, 'y (km, alongshore; flow toward +y)');
end

function add_style_key_(ax, sty, txt, ink)
h = gobjects(1, numel(sty));
for s = 1:numel(sty)
    h(s) = plot(ax, NaN, NaN, sty{s}, 'Color', ink, 'LineWidth', 2, 'DisplayName', txt{s});
end
legend(ax, h, 'Location', 'best');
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
    error('cape_dye_export: no run folder matching "%s" under %s', name, root);
elseif numel(c) > 1
    fprintf('Several folders match "%s":\n', name);
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('cape_dye_export: "%s" is ambiguous; pass cluster/run or a full path', name);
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
error('cape_dye_export: none of {%s} in %s', strjoin(names, ', '), f);
end
