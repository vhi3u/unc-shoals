function offshore_vort_origin(runs, varargin)
% offshore_vort_origin(runs, ...)
%
% Where does the offshore vorticity come from: the east boundary, the north or
% south boundary, or the jet? From the surface slice top_*.nc (Ro = vorticity/f),
% per run:
%   x-t   the largest |Ro| over y (strip .. Ly - strip) at each x and time.
%         Streaks that start at x = Lx and run west: made at the east boundary.
%         Streaks that start at the jet's edge (x ~ jet_xs) and run east: shed
%         by the jet and carried offshore.
%   y-t   the largest |Ro| over the outer band x > Lx - 'band_km', at each y.
%         Streaks from y = 0 or Ly: they come in through the south or north
%         boundary, or are made at a corner.
% and prints, per x band offshore of the jet, the first day |Ro| passes
% 'thr', and where.
%
%   offshore_vort_origin({'preprod_test1_kappa/PT1K_Zs0_L10', 'preprod_test2_east/PT2E_Zs0_L10'})
%   offshore_vort_origin('preprod_test2_east/PT2E_cape', 'thr', 0.2)
%
% 'trim_km' leaves the last km at x = Lx out of the y-t panel and the bands, to
% tell a boundary-cell signal from eddies in the interior.
%
% Runs are found as in locate_extremes (label, cluster/label, folder or path).
% The jet's offshore edge (jet_xs) and the strip, if any, come from
% sweep_metadata_*.nc. Writes <outdir>/offshore_vort_origin_<name>.png (outdir
% default: the repo's plots/; name default: the first run's label).

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'strip', 20);        % km, the y strips left out of the x-t panel
addParameter(ip, 'band_km', 15);      % km, the outer band for the y-t panel
addParameter(ip, 'trim_km', 0);     % km at x = Lx left out of the y-t band and the bands
addParameter(ip, 'thr', 0.1);         % |Ro| that counts as a feature
addParameter(ip, 'clim', 0.5);        % colour limit for |Ro|
addParameter(ip, 'name', '');
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
nr = numel(runs);

f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 430 * nr 900]);
tl = tiledlayout(f, 2, nr, 'TileSpacing', 'compact', 'Padding', 'compact');
for r = 1:nr
    d = find_run_(runs{r}, o.root);
    [~, folder] = fileparts(d);
    label = regexprep(folder, '^sweep_\d+_', '');
    if r == 1 && isempty(o.name), o.name = label; end
    ftop = dir(fullfile(d, 'top_*.nc')); ftop = fullfile(d, ftop(1).name);
    x = double(rd_(ftop, {'x_caa', 'xC'})) / 1e3; y = double(rd_(ftop, {'y_aca', 'yC'})) / 1e3;
    t = double(ncread(ftop, 'time')) / 86400;
    land = double(ncread(ftop, 'bottom_height')) >= 0;
    nx = numel(x); ny = numel(y); nt = numel(t);
    Lx = x(end) + (x(2) - x(1)) / 2; Ly = y(end) + (y(2) - y(1)) / 2;
    xs = 47.5; xe = NaN;
    fm = dir(fullfile(d, 'sweep_metadata_*.nc'));
    if ~isempty(fm)
        fm = fullfile(d, fm(1).name);
        try, xs = double(ncreadatt(fm, '/', 'jet_xs')); if xs > 1e3, xs = xs / 1e3; end, catch, end
        try, w = double(ncreadatt(fm, '/', 'east_sponge_width')); if w > 0, xe = Lx - w / 1e3; end, catch, end
    end
    jy = y >= o.strip & y <= Ly - o.strip;
    ix = x >= Lx - o.band_km & x <= Lx - o.trim_km;
    XT = nan(nx, nt); YT = nan(ny, nt);
    % first day |Ro| > thr in each band offshore of the jet
    xr = Lx - o.trim_km;
    edges = [xs + 10, 70, 85, xr]; edges = unique(edges(edges >= xs + 10 & edges <= xr));
    nb = numel(edges) - 1; first = nan(nb, 3);
    for n = 1:nt
        R = abs(double(ncread(ftop, 'Ro', [1 1 1 n], [Inf Inf 1 1])));
        R(land) = NaN;
        XT(:, n) = max(R(:, jy), [], 2);
        YT(:, n) = max(R(ix, :), [], 1)';
        for b = 1:nb
            if ~isnan(first(b, 1)), continue, end
            m = false(nx, ny); m(x >= edges(b) & x < edges(b + 1), jy) = true;
            Rb = R; Rb(~m) = NaN;
            [v, k] = max(Rb(:));
            if v > o.thr
                [i, j] = ind2sub([nx ny], k); first(b, :) = [t(n), x(i), y(j)];
            end
        end
    end
    fprintf('\n%s: |Ro| > %.2f first, offshore of the jet (jet_xs %.1f km; y %g-%g km)\n', ...
            label, o.thr, xs, o.strip, Ly - o.strip);
    for b = 1:nb
        if isnan(first(b, 1))
            fprintf('  x %5.1f-%5.1f km: never\n', edges(b), edges(b + 1));
        else
            fprintf('  x %5.1f-%5.1f km: day %5.1f at x = %5.1f, y = %5.1f km\n', edges(b), edges(b + 1), first(b, :));
        end
    end

    ax = nexttile(tl, r);
    imagesc(ax, x, t, XT'); set(ax, 'YDir', 'normal'); clim(ax, [0 o.clim]); colormap(ax, turbo);
    hold(ax, 'on'); xline(ax, xs, 'w--'); if ~isnan(xe), xline(ax, xe, 'w:'); end
    xlabel(ax, 'x (km)'); ylabel(ax, 'day');
    title(ax, {strrep(label, '_', '\_'), sprintf('max |Ro| over y %g-%g km', o.strip, Ly - o.strip)});
    ax = nexttile(tl, nr + r);
    imagesc(ax, y, t, YT'); set(ax, 'YDir', 'normal'); clim(ax, [0 o.clim]); colormap(ax, turbo);
    hold(ax, 'on'); xline(ax, o.strip, 'w:'); xline(ax, Ly - o.strip, 'w:');
    xlabel(ax, 'y (km)'); ylabel(ax, 'day');
    if o.trim_km > 0
        title(ax, sprintf('max |Ro| over x %g-%g km', Lx - o.band_km, Lx - o.trim_km));
    else
        title(ax, sprintf('max |Ro| over x > %g km', Lx - o.band_km));
    end
end
cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = '|Ro| = |\zeta| / f';
title(tl, {'Offshore vorticity', 'dashed: jet edge; dotted: strip edges'});
if ~isfolder(o.outdir), mkdir(o.outdir); end
png = fullfile(char(java.io.File(o.outdir).getCanonicalPath()), ['offshore_vort_origin_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 110); close(f);
fprintf('Wrote %s\n', png);
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);                       % cluster/label
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));  c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
    name = lab;
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]); c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c), error('offshore_vort_origin: no run folder matching "%s" under %s', name, root); end
if numel(c) > 1
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('offshore_vort_origin: "%s" is ambiguous; pass a full path', name);
end
d = fullfile(c.folder, c.name);
end

function d = rd_(f, names)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
error('offshore_vort_origin: none of {%s} in %s', strjoin(names, ', '), f);
end
