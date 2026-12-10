function eke_surface_map(runs, varargin)
% eke_surface_map(runs, ...)
%
% Surface EKE of the LAST averaged window of time_avg_3d, side by side for
% several runs, on one colour scale:
%     EKE = 1/2 (<uu> - <u>^2 + <vv> - <v>^2)     (horizontal, as ape_budget)
% at the top grid level, where <.> is the window mean the model saved (5 days
% with cape_dye, else 10). It therefore holds fluctuations shorter than the
% window only. x > 90 km is left out; land and dry cells are grey.
%
% runs: cell of run names (cluster/label, label, or folder), as steering_test.
%   eke_surface_map('front')     IF_b1 and IF_ideal
%   eke_surface_map('front+control')   ... and PT2E_Zs0_L10, the no-front run
% Options:
%   'root'   sweep_output root (default: derecho scratch, or ../sweep_output)
%   'clim'   colour limits, log10 cm^2/s^2 (default: shared 1st-99.5th percentile)
%   'Xmax'   km (default 90)
%   'name'   output name (default 'front')
%   'outdir' default ../plots
% Writes <outdir>/eke_surface_<name>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'clim', []);
addParameter(ip, 'Xmax', 90);
addParameter(ip, 'name', 'front');
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs)
    switch char(runs)
        case 'front',         runs = {'interior_front/IF_b1_Zs0_L10', 'interior_front/IF_ideal_Zs0_L10'};
        case 'front+control', runs = {'interior_front/IF_b1_Zs0_L10', 'interior_front/IF_ideal_Zs0_L10', ...
                                      'preprod_test2_east/PT2E_Zs0_L10'};
        otherwise,            runs = cellstr(runs);
    end
end
if ~isfolder(o.outdir), mkdir(o.outdir); end

n = numel(runs); R = cell(1, n);
for k = 1:n
    fprintf('eke_surface_map: %s ... ', runs{k});
    R{k} = one_run_(find_run_(runs{k}, o.root), o);
    fprintf('days %.1f-%.1f, max %.0f cm^2/s^2, mean over the wet surface %.1f cm^2/s^2\n', ...
            R{k}.t0, R{k}.t1, max(R{k}.E(:), [], 'omitnan'), mean(R{k}.E(:), 'omitnan'));
end

L = cellfun(@(r) log10(r.E(r.E > 0)), R, 'UniformOutput', false); L = vertcat(L{:});
if isempty(o.clim), clim_ = [prctile(L, 1), prctile(L, 99.5)]; else, clim_ = o.clim; end

f = figure('Color', 'w', 'Position', [40 40 360 * n + 120, 720], 'Visible', 'off');
tl = tiledlayout(f, 1, n, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:n
    r = R{k};
    ax = nexttile(tl); hold(ax, 'on'); box(ax, 'on');
    G = log10(r.E); G(r.E <= 0) = clim_(1);
    h = pcolor(ax, r.x, r.y, G'); set(h, 'EdgeColor', 'none');
    set(ax, 'Color', [0.82 0.82 0.82]);                         % land, dry cells
    clim(ax, clim_); axis(ax, 'equal', 'tight');
    xlim(ax, [r.x(1) o.Xmax]);
    try, colormap(ax, cmocean('thermal')); catch, colormap(ax, turbo); end
    title(ax, {strrep(r.label, '_', '\_'), sprintf('days %.0f-%.0f, surface', r.t0, r.t1)}, 'FontSize', 10);
    xlabel(ax, 'x (km)'); if k == 1, ylabel(ax, 'y (km)'); end
end
cb = colorbar(ax); cb.Layout.Tile = 'east';
cb.Label.String = 'EKE (cm^2 s^{-2})';
tk = ceil(clim_(1)):floor(clim_(2)); cb.Ticks = tk; cb.TickLabels = compose('%g', 10 .^ tk);
title(tl, 'Surface EKE = (\langleu''u''\rangle + \langlev''v''\rangle)/2, last averaged window', 'FontSize', 12);
png = fullfile(char(java.io.File(o.outdir).getCanonicalPath()), ['eke_surface_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 150); close(f);
fprintf('Wrote %s\n', png);
end

% ═════════════════════════════════════════════════════════════════════════
function r = one_run_(d, o)
[~, folder] = fileparts(d);
r.label = regexprep(folder, '^sweep_\d+_', '');
fa = dir(fullfile(d, 'time_avg_3d_*.nc'));
if isempty(fa), error('no time_avg_3d_*.nc in %s', d); end
fa = fullfile(d, fa(1).name);
x = double(rd_(fa, {'x_caa', 'xC', 'xc'})); y = double(rd_(fa, {'y_aca', 'yC', 'yc'}));
z = double(rd_(fa, {'z_aac', 'zC', 'zc'}));
t = double(ncread(fa, 'time')) / 86400; nt = numel(t); nz = numel(z);
if nt >= 2, r.t0 = t(nt) - (t(nt) - t(nt - 1)); else, r.t0 = 0; end
r.t1 = t(nt);
nx = find(x <= o.Xmax * 1e3, 1, 'last');
get2 = @(names) squeeze(double(ncread(fa, pick_(fa, names), [1 1 nz nt], [nx numel(y) 1 1])));
u = get2({'u_c', 'u'}); v = get2({'v_c', 'v'});
uu = get2({'uu'}); vv = get2({'vv'}); T = get2({'T'});
E = 0.5 * ((uu - u .^ 2) + (vv - v .^ 2)) * 1e4;        % cm^2/s^2
E(T == 0) = NaN;                                          % land / dry top cell
E(E < 0) = 0;                                             % round-off
r.E = E; r.x = x(1:nx) / 1e3; r.y = y / 1e3;
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));  c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
end
error('no run folder matching "%s" under %s', name, root);
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
error('none of {%s} in %s', strjoin(names, ', '), f);
end
