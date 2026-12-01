function T = shoal_slopes(shoals, varargin)
% T = shoal_slopes(shoals, ...)
%
% Slopes of real cape-attached shoals from GEBCO (or any lat/lon/elevation
% NetCDF), to put the models' geometry in context: Chor & Wenegrat's headland
% has alpha = H/L = 0.2, our LES 0.1, our prototype Diamond Shoals
% H/L = 19 m / 10 km = 0.0019. Which of these is a shoal's "slope" depends on
% the question, so several are measured:
%
%   axis         the shoal's axis: the bearing from the cape point along which
%                the bottom stays shallower than 'crest_cut' (default 10 m)
%                the farthest; reach = that distance
%   crest        median depth along the axis over the reach
%   shelf        depth at the reach's end off the axis: the median, along
%                the axis, of the deepest point within 'side' km either side
%   H            relief: shelf depth - crest depth
%   bulk H/L     H over half the reach (the prototype's definition: L = 10 km
%                for Diamond Shoals, half its reach)
%   flank        per cross-axis transect (every 1 km along the axis), each
%                side: relief over the distance from the crest to where 90%
%                of it is reached; median over transects and both sides.
%                The obstacle's side slope, Chor's alpha for a headland.
%   max |grad h| 95th percentile of |grad h| over the shoal (the region
%                within 'side' km of the axis, over the reach)
%   shelf slope  cross-shelf slope away from the shoal: depth change over
%                distance between the 'coast_cut' (default 5 m) and the
%                shelf depth, along the bearing perpendicular to the coast,
%                'shelf_offset' km up the coast from the cape (default 40)
%
% GEBCO's 15" grid (~0.4 km) smooths the steepest flanks: flank slopes here
% are LOWER BOUNDS. NOAA's Coastal Relief Model (3", ~90 m) would be better.
%
% shoals: struct array, one per shoal, fields
%   name, file (NetCDF with lat, lon, elevation), cape ([lat lon] of the cape
%   point), and optionally bearings (degrees clockwise from north to search
%   for the axis, default 60:2:220), coast_bearing (direction up the coast
%   from the cape, default 0 = north, for the shelf transect)
% With no argument: Diamond Shoals from the repo's GEBCO tile.
%
% Options: 'crest_cut' (10), 'coast_cut' (5), 'side' (15 km),
%          'shelf_offset' (40 km), 'name' (figure name), 'zoom' (map half-width, 60 km)
% Prints a table, returns it, and writes plots/shoal_slopes_<name>.png.

ip = inputParser;
addParameter(ip, 'crest_cut', 10);
addParameter(ip, 'coast_cut', 5);
addParameter(ip, 'side', 15);
addParameter(ip, 'shelf_offset', 40);
addParameter(ip, 'name', '');
addParameter(ip, 'zoom', 60);
parse(ip, varargin{:});
o = ip.Results;
here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(shoals)
    g = dir(fullfile(here, '..', 'GEBCO_*', '*.nc'));
    if isempty(g), error('shoal_slopes: no GEBCO_*/ tile in the repo; pass shoals'); end
    shoals = struct('name', 'Diamond Shoals', 'file', fullfile(g(1).folder, g(1).name), ...
                    'cape', [35.2235 -75.5296]);
end

R = cell(numel(shoals), 1);
for k = 1:numel(shoals)
    R{k} = one_(shoals(k), o);
end

T = table(cellfun(@(r) r.reach, R), cellfun(@(r) r.bearing, R), cellfun(@(r) r.crest, R), ...
          cellfun(@(r) r.shelf, R), cellfun(@(r) r.H, R), cellfun(@(r) r.bulk, R), ...
          cellfun(@(r) r.flank, R), cellfun(@(r) r.flank_up, R), cellfun(@(r) r.flank_dn, R), ...
          cellfun(@(r) r.gmax, R), cellfun(@(r) r.shelf_slope, R), ...
          'RowNames', cellfun(@(r) r.name, R, 'UniformOutput', false), ...
          'VariableNames', {'reach_km', 'bearing', 'crest_m', 'shelf_m', 'H_m', 'bulk_HL', 'flank', ...
                            'flank_side1', 'flank_side2', 'grad95', 'shelf_slope'});
fprintf('\nShoal slopes from %s (crest: shallower than %g m along the axis)\n\n', 'GEBCO', o.crest_cut);
fprintf('%-20s %8s %8s %8s %8s %6s %9s %9s %9s %9s %9s %10s\n', 'shoal', 'reach km', 'bearing', 'crest m', ...
        'shelf m', 'H m', 'H/(L/2)', 'flank', 'flank 1', 'flank 2', 'grad95', 'shelf');
fprintf('%s\n', repmat('-', 1, 124));
for k = 1:numel(R)
    r = R{k};
    fprintf('%-20s %8.1f %8.0f %8.1f %8.1f %6.1f %9.4f %9.4f %9.4f %9.4f %9.4f %10.5f\n', r.name, r.reach, ...
            r.bearing, r.crest, r.shelf, r.H, r.bulk, r.flank, r.flank_up, r.flank_dn, r.gmax, r.shelf_slope);
end
fprintf(['\nH/(L/2): relief over half the reach (the LES prototype''s definition). flank: median side slope\n' ...
         '(relief over the crest-to-90%%-relief distance) over cross-axis transects; flank 1, 2: the two sides\n' ...
         '(1: counterclockwise of the axis). grad95: 95th percentile |grad h| over the shoal. shelf: cross-shelf\n' ...
         'slope %g km up the coast. GEBCO''s ~0.4 km grid smooths the flanks: lower bounds.\n' ...
         'For scale: Chor & Wenegrat alpha = 0.2, our LES 0.1, LES prototype 0.0019.\n\n'], o.shelf_offset);

% ── figure: one row per shoal: |grad h| map with the axis, axis profile, cross sections
if isempty(o.name), o.name = strjoin(regexprep(cellfun(@(r) r.name, R, 'UniformOutput', false)', '\s+', '_'), '__'); end
outdir = fullfile(here, '..', 'plots');
if ~isfolder(outdir), mkdir(outdir); end
ink2 = [0.4 0.4 0.4];
f = figure('Color', 'w', 'Position', [50 50 1900 520 * numel(R) + 60], 'Visible', 'off');
tl = tiledlayout(f, numel(R), 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:numel(R)
    r = R{k};
    ax = nexttile(tl);
    G = r.G; G(r.D <= 0) = NaN;
    pcolor(ax, r.X, r.Y, log10(G)'); shading(ax, 'flat');
    colormap(ax, seq_()); clim(ax, [-4 -1]);
    hold(ax, 'on');
    contour(ax, r.X, r.Y, r.D', [5 10 20 30 50], 'Color', [0.2 0.2 0.2], 'LineWidth', 0.5);
    contour(ax, r.X, r.Y, double(r.D' > 0), [0.5 0.5], 'k', 'LineWidth', 1.2);
    plot(ax, r.ax_x, r.ax_y, 'w-', 'LineWidth', 2);
    plot(ax, r.sh_x, r.sh_y, 'w--', 'LineWidth', 1.5);
    set(ax, 'Color', [0.75 0.75 0.75], 'Layer', 'top', 'TickDir', 'out');
    axis(ax, 'equal');
    xlim(ax, [-1 1] * o.zoom); ylim(ax, [-1 1] * o.zoom);
    xlabel(ax, 'x (km east of the cape)'); ylabel(ax, 'y (km north)');
    title(ax, sprintf('%s: log_{10}|\\nabla h|; isobaths 5, 10, 20, 30, 50 m; axis (solid), shelf transect (dashed)', r.name));
    cb = colorbar(ax); cb.Label.String = 'log_{10} |\nabla h|';

    ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
    set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2, 'YDir', 'reverse');
    plot(ax, r.ax_s, r.ax_d, '-', 'Color', [0.15 0.49 0.88], 'LineWidth', 2, 'DisplayName', 'along the axis');
    plot(ax, r.sh_s, r.sh_d, '-', 'Color', [0.93 0.27 0.28], 'LineWidth', 2, 'DisplayName', ...
         sprintf('shelf, %g km up the coast', o.shelf_offset));
    xline(ax, r.reach, ':', 'reach', 'Color', ink2, 'HandleVisibility', 'off');
    yline(ax, r.crest, ':', 'crest', 'Color', ink2, 'HandleVisibility', 'off');
    yline(ax, r.shelf, ':', 'shelf', 'Color', ink2, 'HandleVisibility', 'off');
    ylim(ax, [0, max(60, 2.5 * r.shelf)]); xlim(ax, [0, o.zoom]);
    xlabel(ax, 'distance from the coast (km)'); ylabel(ax, 'depth (m)');
    title(ax, 'depth along the shoal axis and across the shelf');
    legend(ax, 'Location', 'southeast');

    ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
    set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2, 'YDir', 'reverse');
    nt = numel(r.xs_d);
    cm = parula(max(nt, 2));
    for q = 1:nt
        plot(ax, r.xs_n, r.xs_d{q}, '-', 'Color', cm(q, :), 'LineWidth', 1);
    end
    xline(ax, 0, ':', 'Color', ink2);
    xlabel(ax, 'distance across the axis (km; + = side 2)'); ylabel(ax, 'depth (m)');
    title(ax, sprintf('cross-axis sections every 1 km (blue: near the cape); median flank slope %.4f', r.flank));
end
title(tl, 'Real shoal slopes from GEBCO (15", ~0.4 km: flanks are lower bounds)', 'FontWeight', 'bold');
png = fullfile(outdir, ['shoal_slopes_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_(s, o)
r.name = s.name;
lat = double(ncread(s.file, 'lat')); lon = double(ncread(s.file, 'lon'));
E = double(ncread(s.file, 'elevation'));                 % lon x lat, up positive
if size(E, 1) ~= numel(lon), E = E'; end
lat0 = s.cape(1); lon0 = s.cape(2);
if lat0 < min(lat) || lat0 > max(lat) || lon0 < min(lon) || lon0 > max(lon)
    error('shoal_slopes: %s cape (%g, %g) is outside %s', s.name, lat0, lon0, s.file);
end
% local metric, km from the cape
kx = 111.32 * cosd(lat0); ky = 110.57;
r.X = (lon - lon0) * kx; r.Y = (lat - lat0) * ky;
D = -E;                                                   % depth, + down; land <= 0
r.D = D;
F = griddedInterpolant({r.X, r.Y}, D, 'linear', 'none');
Fq = @(a, b) reshape(F(a(:), b(:)), size(a));      % points, any shape
[gy, gx] = gradient(D, r.Y(2) - r.Y(1), r.X(2) - r.X(1));  % per km
r.G = hypot(gx, gy) / 1e3;                                % m/m

brs = 60:2:220; if isfield(s, 'bearings') && ~isempty(s.bearings), brs = s.bearings; end
ds = 0.1; smax = 60;
sv = 0:ds:smax;
best = -1;
for b = brs
    d = Fq(sv * sind(b), sv * cosd(b));
    wet = d > 0;
    first = find(wet, 1);                                 % leave the land at the cape
    if isempty(first), continue; end
    j = first;
    while j < numel(sv) && isfinite(d(j + 1)) && d(j + 1) < o.crest_cut, j = j + 1; end
    if sv(j) > best, best = sv(j); r.bearing = b; s0 = sv(first); end
end
r.reach = best;
b = r.bearing;
ux = sind(b); uy = cosd(b);                               % along the axis
nx = -uy; ny = ux;                                        % across (side 2: +n, clockwise... see table note)
r.ax_s = sv; r.ax_d = Fq(sv * ux, sv * uy);
r.ax_x = sv(sv <= r.reach + 10) * ux; r.ax_y = sv(sv <= r.reach + 10) * uy;
on = sv >= s0 & sv <= r.reach;
r.crest = median(r.ax_d(on), 'omitnan');

% cross-axis transects every 1 km along the reach
nv = -o.side:ds:o.side; r.xs_n = nv;
sl = []; up = []; dn = []; shelfs = []; r.xs_d = {};
for a = ceil(s0):1:floor(r.reach)
    d = Fq(a * ux + nv * nx, a * uy + nv * ny);
    r.xs_d{end + 1} = d;
    [dc, ic] = min(d);                                    % the crest on this transect
    for side = [-1 1]
        if side < 0, idx = ic:-1:1; else, idx = ic:numel(nv); end
        dd = d(idx);
        if any(~isfinite(dd)) || any(dd <= 0)             % reaches land or the tile edge
            continue
        end
        hs = max(dd); rel = hs - dc;
        if rel < 2, continue; end
        j = find(dd >= dc + 0.9 * rel, 1);
        slope = 0.9 * rel / (abs(nv(idx(j)) - nv(ic)) * 1e3);
        sl(end + 1) = slope; shelfs(end + 1) = hs;        %#ok<AGROW>
        if side < 0, up(end + 1) = slope; else, dn(end + 1) = slope; end %#ok<AGROW>
    end
end
r.flank = median(sl, 'omitnan'); r.flank_up = median(up, 'omitnan'); r.flank_dn = median(dn, 'omitnan');
if isempty(sl), r.flank = NaN; end
if isempty(up), r.flank_up = NaN; end
if isempty(dn), r.flank_dn = NaN; end
r.shelf = median(shelfs, 'omitnan');
r.H = r.shelf - r.crest;
r.bulk = r.H / (r.reach / 2 * 1e3);

% 95th percentile |grad h| over the shoal region
[XX, YY] = ndgrid(r.X, r.Y);
along = XX * ux + YY * uy; across = XX * nx + YY * ny;
reg = along >= s0 & along <= r.reach & abs(across) <= o.side & D > 0;
r.gmax = prctile(r.G(reg), 95);

% cross-shelf transect, shelf_offset km up the coast
cb = 0; if isfield(s, 'coast_bearing') && ~isempty(s.coast_bearing), cb = s.coast_bearing; end
px = o.shelf_offset * sind(cb); py = o.shelf_offset * cosd(cb);
ob = cb + 90;                                             % offshore (east for a north-running coast)
d = Fq(px + sv * sind(ob), py + sv * cosd(ob));
r.sh_x = px + sv * sind(ob); r.sh_y = py + sv * cosd(ob);
% start at the last land crossing (a barrier island has a sound behind it)
c0 = find(d <= 0, 1, 'last'); if isempty(c0), c0 = 1; end
first = find(d(c0:end) > o.coast_cut, 1) + c0 - 1;
last = find(d(c0:end) >= r.shelf, 1) + c0 - 1;
r.sh_s = sv - sv(c0); r.sh_d = d;
r.sh_s(1:c0 - 1) = NaN;
if isempty(first) || isempty(last) || last <= first
    r.shelf_slope = NaN;
else
    r.shelf_slope = (d(last) - d(first)) / ((sv(last) - sv(first)) * 1e3);
end
end

function cm = seq_()
if exist('cmocean', 'file') == 2, cm = cmocean('thermal'); else, cm = parula(256); end
end
