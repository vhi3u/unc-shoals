function [hb, xf, yf] = model_bathymetry_fig(run, varargin)
% MODEL_BATHYMETRY_FIG  3D figure of the bottom a run's model actually uses, saved as .fig
%
%   model_bathymetry_fig('RG_z4_nu4_shoal')
%   model_bathymetry_fig('RG_z4_nu4_shoal', 'root', '/path/to/sweep_output', 'exag', 500)
%
% One flat tile per grid cell at the cell's bottom, with vertical walls between
% cells: no interpolation. The bottom is bottom_height from the run's top_*.nc,
% which Oceananigans writes from the grid after it has applied its own rules:
%   partial cells  the bottom inside the bottom cell, lowered to z+ - min_frac*dz
%                  if the cell would be thinner than that
%   full cells     the bottom face of the lowest wet cell (a cell is solid when
%                  its centre is at or below bottom_height)
% The partial-cell rule is applied again here; it should change nothing, and
% the number of columns it changes is printed.
%
% Options:
%   'root'    sweep_output root (default: derecho scratch, or ../sweep_output)
%   'outdir'  where the .fig goes (default: plots/ beside tools/)
%   'exag'    vertical exaggeration, x and y in km and z in m (default 1000:
%             1 m of depth is drawn as 1 km)
%
% Writes <outdir>/model_bathymetry_<label>.fig. Land (bottom >= 0) is brown,
% in the same surface. Open it with openfig(...); for the cell edges on a
% zoomed view: set(findobj(gcf, 'Tag', 'bottom'), 'EdgeColor', 'k')

here = fileparts(mfilename('fullpath'));
root0 = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
if ~isfolder(root0), root0 = fullfile(here, '..', 'sweep_output'); end
ip = inputParser;
addParameter(ip, 'root', root0);
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
addParameter(ip, 'exag', 1000);
parse(ip, varargin{:});
o = ip.Results;

d = find_run_(run, o.root);
[~, label] = fileparts(d);
label = regexprep(label, '^sweep_\d+_', '');
ftop = dir(fullfile(d, 'top_*.nc'));
if isempty(ftop), error('model_bathymetry_fig: no top_*.nc in %s', d); end
ftop = fullfile(d, ftop(1).name);
fprintf('Reading %s\n', ftop);

hb = double(ncread(ftop, 'bottom_height')); hb = hb(:, :, 1, 1);
f3 = [dir(fullfile(d, 'time_avg_3d_*.nc')); dir(fullfile(d, '*3d*.nc'))];
x = rd_(ftop, {'x_caa', 'xC', 'xc'}, []); y = rd_(ftop, {'y_aca', 'yC', 'yc'}, []);
for k = 1:numel(f3)
    if ~isempty(x) && ~isempty(y), break; end
    x = rd_(fullfile(d, f3(k).name), {'x_caa', 'xC', 'xc'}, []);
    y = rd_(fullfile(d, f3(k).name), {'y_aca', 'yC', 'yc'}, []);
end
if isempty(x) || isempty(y), error('model_bathymetry_fig: no x or y coordinate in %s', d); end
x = double(x(:)); y = double(y(:));
dx = x(2) - x(1); dy = y(2) - y(1);
xf = [x - dx / 2; x(end) + dx / 2];
yf = [y - dy / 2; y(end) + dy / 2];

% vertical faces of the underlying grid, from a 3D output file
zf = [];
for k = 1:numel(f3)
    zf = rd_(fullfile(d, f3(k).name), {'z_aaf', 'zF', 'zf'}, []);
    if isempty(zf)
        zc = rd_(fullfile(d, f3(k).name), {'z_aac', 'zC', 'zc'}, []);
        if numel(zc) > 1
            zc = double(zc(:));
            zf = [zc(1) - (zc(2) - zc(1)) / 2; (zc(1:end-1) + zc(2:end)) / 2; zc(end) + (zc(end) - zc(end-1)) / 2];
        end
    end
    if ~isempty(zf), zf = double(zf(:)); break; end
end
if isempty(zf), error('model_bathymetry_fig: no z coordinate in any 3D file of %s', d); end
zf = zf(zf <= 0 + 1e-9);
zf = zf(:)';

fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
fm = ''; if ~isempty(fmeta), fm = fullfile(d, fmeta(1).name); end
[pc, ef] = partial_cells_(label, fm);

% the bottom the model uses
hm = min(max(hb, zf(1)), 0);
if pc
    k = discretize(hm, zf);                              % bottom cell: zf(k) <= hm < zf(k+1)
    ok = ~isnan(k) & hm < 0;
    zp = nan(size(hm)); zp(ok) = zf(k(ok) + 1);
    dzc = nan(size(hm)); dzc(ok) = zf(k(ok) + 1) - zf(k(ok));
    hnew = hm; hnew(ok) = min(zp(ok) - ef * dzc(ok), hm(ok));
    nchg = nnz(abs(hnew - hm) > 1e-6);
    fprintf('  partial cells, min_frac %g: the rule changes %d of %d columns (0 if the file holds the model''s bottom)\n', ...
            ef, nchg, numel(hm));
    hm = hnew;
else
    zc = (zf(1:end-1) + zf(2:end)) / 2;
    kw = arrayfun(@(h) find(zc > h, 1), hm, 'UniformOutput', false);   % first wet centre
    for n = 1:numel(hm)
        if isempty(kw{n}), hm(n) = 0; else, hm(n) = zf(kw{n}); end
    end
    fprintf('  full cells: bottom snapped to the faces\n');
end
land = hm >= 0;
fprintf('  x %g-%g km (%d), y %g-%g km (%d), %d levels, bottom %.2f to %.2f m\n', ...
        xf(1)/1e3, xf(end)/1e3, numel(x), yf(1)/1e3, yf(end)/1e3, numel(y), numel(zf) - 1, min(hm(:)), max(hm(~land)));

% One surface, so the walls between land and water (the 5 m coastal cliff)
% are drawn too. Land gets the first colormap entry (brown): its colour value
% sits one bin below the water's range. x and y stay vectors: a .fig with
% full X/Y matrices takes minutes to open.
[xs, ys, ZZ] = tiles_(xf / 1e3, yf / 1e3, hm);
if exist('cmocean', 'file') == 2, cw = flipud(cmocean('deep', 255)); else, cw = parula(255); end   % deep water dark
zlo = min(hm(:)); bin = (0 - zlo) / size(cw, 1);
CC = ZZ; CC(tiles_mask_(land)) = zlo - bin / 2;
f = figure('Color', 'w', 'Position', [100 100 1200 800], 'Name', label);
ax = axes(f);
hs = surf(ax, xs, ys, ZZ', CC', 'EdgeColor', 'none', 'FaceColor', 'flat', 'Tag', 'bottom');
colormap(ax, [0.62 0.52 0.38; cw]);
clim(ax, [zlo - bin, 0]);
cb = colorbar(ax); cb.Label.String = 'bottom (m)'; cb.Limits = [zlo 0];
daspect(ax, [1 1 1000 / o.exag]);
xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)'); zlabel(ax, 'z (m)');
if pc, desc = sprintf('partial cells, min_frac %g', ef); else, desc = 'full cells'; end
title(ax, {sprintf('%s: model bottom, one tile per cell (%s)', strrep(label, '_', '\_'), strrep(desc, '_', '\_')), ...
           sprintf('\\Deltax = %g m, \\Deltay = %g m, \\Deltaz = %g m; vertical exaggeration %g', dx, dy, zf(end) - zf(end-1), o.exag)});
view(ax, -35, 40);
lighting(ax, 'gouraud'); camlight(ax, 'headlight'); material(hs, 'dull');
axis(ax, 'tight'); grid(ax, 'on'); box(ax, 'on');
rotate3d(f, 'on');

if ~isfolder(o.outdir), mkdir(o.outdir); end
out = fullfile(o.outdir, sprintf('model_bathymetry_%s.fig', label));
savefig(f, out, 'compact');
fprintf('Wrote %s\n', out);
if nargout == 0, clear hb xf yf; end
end

function [xs, ys, ZZ] = tiles_(xf, yf, h)
% node vectors (2nx, 2ny) and heights: cell (i, j) spans nodes 2i-1:2i, 2j-1:2j, all at h(i, j)
nx = numel(xf) - 1; ny = numel(yf) - 1;
xs = reshape([xf(1:nx)'; xf(2:nx+1)'], [], 1);
ys = reshape([yf(1:ny)'; yf(2:ny+1)'], [], 1);
ZZ = kron(h, ones(2));
end

function m = tiles_mask_(a)
m = logical(kron(double(a), ones(2)));
end

function [pc, ef] = partial_cells_(label, fm)
% partial cells and min_frac: from the metadata, else from the run's entry in
% src/sweep/*.toml; full cells if neither says (as in cape_streamfunction.m)
pc = []; ef = 0.5;
if ~isempty(fm), pc = gatt_(fm, 'partial_cells', []); ef = gatt_(fm, 'min_frac', 0.5); end
if ~isempty(pc), pc = pc == 1; return; end
pc = false;
here = fileparts(mfilename('fullpath'));
tf = dir(fullfile(here, '..', 'src', 'sweep', '*.toml'));
for k = 1:numel(tf)
    txt = fileread(fullfile(tf(k).folder, tf(k).name));
    blocks = strsplit(txt, '[[runs]]');
    for b = 2:numel(blocks)
        if isempty(regexp(blocks{b}, ['run_label\s*=\s*"' regexptranslate('escape', label) '"'], 'once')), continue; end
        pc = ~isempty(regexp(blocks{b}, 'partial_cells\s*=\s*true', 'once'));
        t = regexp(blocks{b}, 'min_frac\s*=\s*([0-9.eE+-]+)', 'tokens', 'once');
        if ~isempty(t), ef = str2double(t{1}); end
        fprintf('  %s: found in %s\n', label, tf(k).name);
        return;
    end
end
warning('model_bathymetry_fig: %s not in the metadata or src/sweep/*.toml; assuming full bottom cells', label);
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]);
c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c)
    error('model_bathymetry_fig: no run folder matching "%s" under %s', name, root);
elseif numel(c) > 1
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('model_bathymetry_fig: "%s" is ambiguous; pass a full path', name);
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
error('model_bathymetry_fig: none of {%s} in %s', strjoin(names, ', '), f);
end
