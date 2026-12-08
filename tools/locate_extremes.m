function locate_extremes(run, varargin)
% locate_extremes(run, ...)
%
% Where do T and S leave the range of the initial profile? Finds every cell,
% in the surface slice (top_*.nc) and the shoal-axis section (midy_*.nc), with
% T or S outside [initial min - tol, initial max + tol], and reports how many
% there are and where: near the north (outflow) or south (inflow) boundary,
% the east boundary, the coast (land), or the interior. Writes a map of how
% often each surface cell is out of range, and the worst cells per snapshot.
% Also where the hottest and saltiest surface cell is in each snapshot, and how
% far it is from the inner edge of the east nudging strip (x = Lx - its width,
% from sweep_metadata_*.nc; the strip's rate rises linearly from 0 there).
%
%   locate_extremes('DSN_cape_v020_N2x6')
%   locate_extremes('cluster_dsstrat/DSN_cape_v020_N2x6', 'tolT', 0.1)
%
% The run is found as in inflow_diagnostics.m (label, cluster/label, folder,
% or path). The initial range is taken from the first snapshot of the section.
% The hottest cell overall is often one corner cell where the coast meets the
% open north boundary (x ~ 0, y ~ Ly), so it also reports the hottest cell away
% from the north and south strips (more than 'edge_km' from y = 0 and Ly), and
% when and where the cells out of range in the east zone (x > Lx - edge_km) are.
% Writes <outdir>/extremes_<label>.png ('outdir', default ../unc-shoals-output).

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'tolT', 0.05);     % degC beyond the initial range that counts
addParameter(ip, 'tolS', 0.02);     % psu
addParameter(ip, 'edge_km', 20);    % "near a boundary" = within this distance
addParameter(ip, 'outdir', fullfile(here, '..', '..', 'unc-shoals-output'));
parse(ip, varargin{:});
o = ip.Results;

d = find_run_(run, o.root);
[~, folder] = fileparts(d);
label = regexprep(folder, '^sweep_\d+_', '');
ftop = dir(fullfile(d, 'top_*.nc'));   ftop = fullfile(d, ftop(1).name);
fmid = dir(fullfile(d, 'midy_*.nc'));  fmid = fullfile(d, fmid(1).name);

x = double(rd_(ftop, {'x_caa', 'xC'})) / 1e3;  y = double(rd_(ftop, {'y_aca', 'yC'})) / 1e3;
t = double(ncread(ftop, 'time')) / 86400;
hb = double(ncread(ftop, 'bottom_height'));                     % nx x ny
land = hb >= 0;
nx = numel(x);  ny = numel(y);  nt = numel(t);

% initial range from the first section snapshot (water cells)
T0 = squeeze(double(ncread(fmid, 'T', [1 1 1 1], [Inf 1 Inf 1])));
S0 = squeeze(double(ncread(fmid, 'S', [1 1 1 1], [Inf 1 Inf 1])));
w0 = T0 ~= 0 | S0 ~= 0;                                         % immersed cells are 0
Tlo = min(T0(w0)) - o.tolT;  Thi = max(T0(w0)) + o.tolT;
Slo = min(S0(w0)) - o.tolS;  Shi = max(S0(w0)) + o.tolS;
fprintf('\n%s: initial T %.2f-%.2f C, S %.3f-%.3f psu (tolerance %.2f C, %.2f psu)\n', ...
        label, Tlo + o.tolT, Thi - o.tolT, Slo + o.tolS, Shi - o.tolS, o.tolT, o.tolS);

% where is a surface cell? (coast = water within 2 cells of land)
[X, Y] = ndgrid(x, y);
nearland = conv2(double(land), ones(5), 'same') > 0 & ~land;
Ly = y(end) + (y(2) - y(1)) / 2;  Lx = x(end) + (x(2) - x(1)) / 2;
zone = repmat("interior", nx, ny);
zone(X > Lx - o.edge_km) = "east";
zone(Y < o.edge_km) = "south (inflow)";
zone(Y > Ly - o.edge_km) = "north (outflow)";
zone(nearland) = "coast";
zones = ["north (outflow)", "south (inflow)", "east", "coast", "interior"];

fm = dir(fullfile(d, 'sweep_metadata_*.nc'));  xe = NaN;
if ~isempty(fm)
    try, w = double(ncreadatt(fullfile(d, fm(1).name), '/', 'east_sponge_width')); if w > 0, xe = Lx - w / 1e3; end, catch, end
end
count = zeros(nx, ny);  worst = zeros(nt, 4);  byzone = zeros(numel(zones), 1);  where = nan(nt, 4);
midy = Y >= o.edge_km & Y <= Ly - o.edge_km;             % away from the y strips
worstmid = nan(nt, 3);  eastbad = nan(nt, 4);             % [T x y]; [count xmin xmax Tmax]
for n = 1:nt
    T = double(ncread(ftop, 'T', [1 1 1 n], [Inf Inf 1 1]));
    S = double(ncread(ftop, 'S', [1 1 1 n], [Inf Inf 1 1]));
    bad = ~land & (T < Tlo | T > Thi | S < Slo | S > Shi);
    count = count + bad;
    for k = 1:numel(zones), byzone(k) = byzone(k) + nnz(bad & zone == zones(k)); end
    Tw = T;  Tw(land) = NaN;
    worst(n, :) = [min(Tw(:)), max(Tw(:)), min(S(~land)), max(S(~land))];
    [~, iT] = max(Tw(:));  Sw = S;  Sw(land) = NaN;  [~, iS] = max(Sw(:));
    where(n, :) = [X(iT), Y(iT), X(iS), Y(iS)];
    Tm_ = Tw;  Tm_(~midy) = NaN;  [tm_, im_] = max(Tm_(:));  worstmid(n, :) = [tm_, X(im_), Y(im_)];
    eb = bad & zone == "east";
    if any(eb(:)), eastbad(n, :) = [nnz(eb), min(X(eb)), max(X(eb)), max(T(eb))]; else, eastbad(n, 1) = 0; end
end

fprintf('\nsurface cells out of range, summed over %d snapshots, by where they are:\n', nt);
for k = 1:numel(zones)
    fprintf('  %-18s %10d  (%.1f%%)\n', zones(k), byzone(k), 100 * byzone(k) / max(sum(byzone), 1));
end
[~, n1] = max(worst(:, 2));  [~, n2] = min(worst(:, 1));
fprintf('\nworst surface T: max %.2f C (day %.1f), min %.2f C (day %.1f)\n', worst(n1, 2), t(n1), worst(n2, 1), t(n2));
fprintf('first snapshot with any out-of-range surface cell: day %.1f\n', t(find(any([worst(:,1) < Tlo, worst(:,2) > Thi], 2), 1)));
fprintf('hottest surface cell then: x = %.1f km, y = %.1f km', where(n1, 1), where(n1, 2));
if ~isnan(xe), fprintf(' (%.1f km from the east strip''s inner edge, x = %.1f km)', where(n1, 1) - xe, xe); end
fprintf('\n');
[~, n3] = max(worstmid(:, 1));
fprintf('hottest surface cell away from the y strips: %.2f C, day %.1f, x = %.1f km, y = %.1f km', worstmid(n3, 1), t(n3), worstmid(n3, 2), worstmid(n3, 3));
if ~isnan(xe), fprintf(' (%.1f km from the strip edge)', worstmid(n3, 2) - xe); end
fprintf('\n');
ke = find(eastbad(:, 1) > 0);
if isempty(ke)
    fprintf('east zone (x > %.0f km): no cells out of range\n', Lx - o.edge_km);
else
    fprintf('east zone (x > %.0f km): out of range in %d snapshots, days %.1f-%.1f, x = %.1f-%.1f km, up to %.2f C\n', ...
            Lx - o.edge_km, numel(ke), t(ke(1)), t(ke(end)), min(eastbad(ke, 2)), max(eastbad(ke, 3)), max(eastbad(ke, 4)));
end
hot = worst(:, 2) > Thi;
if any(hot) && ~isnan(xe)
    dx_ = where(hot, 1) - xe;
    fprintf('snapshots with T above the range: %d of %d; their hottest cell within 2 km of the strip edge in %d, inside the strip in %d, west of it in %d\n', ...
            nnz(hot), nt, nnz(abs(dx_) <= 2), nnz(dx_ > 2), nnz(dx_ < -2));
end

% section: where in depth?
nm = numel(double(ncread(fmid, 'time')));
Tm = squeeze(double(ncread(fmid, 'T', [1 1 1 nm], [Inf 1 Inf 1])));
zc = double(rd_(fmid, {'z_aac', 'zC'}));
wm = Tm ~= 0;
[ib, kb] = find(wm & (Tm < Tlo | Tm > Thi));
if ~isempty(ib)
    fprintf('last section snapshot: %d cells out of range, x = %.0f-%.0f km, z = %.0f to %.0f m\n', ...
            numel(ib), min(x(ib)), max(x(ib)), min(zc(kb)), max(zc(kb)));
end

f = figure('Color', 'w', 'Position', [60 60 1300 650], 'Visible', 'off');
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact');
ax = nexttile(tl);  C = count;  C(land) = NaN;
pcolor(ax, x, y, C' / nt * 100);  shading(ax, 'flat');  axis(ax, 'equal', 'tight');  hold(ax, 'on');
contour(ax, x, y, hb', [-0.01 -0.01], 'k');  if ~isnan(xe), xline(ax, xe, 'm--', 'east strip edge'); end
plot(ax, where(hot, 1), where(hot, 2), 'rx');  cb = colorbar(ax);  cb.Label.String = '% of snapshots out of range';
xlabel(ax, 'x (km)');  ylabel(ax, 'y (km)');  title(ax, 'surface T or S outside the initial range; x: hottest cell when above it');
ax = nexttile(tl);  hold(ax, 'on');  grid(ax, 'on');
plot(ax, t, worst(:, 2), 'r', t, worstmid(:, 1), 'm', t, worst(:, 1), 'b', 'LineWidth', 1.5);
yline(ax, [Tlo + o.tolT, Thi - o.tolT], 'k--');
xlabel(ax, 'day');  ylabel(ax, 'T (C)');  title(ax, 'surface T max (red; magenta: away from the y strips), min (blue); dashed: initial range');
title(tl, label, 'Interpreter', 'none', 'FontWeight', 'bold');
if ~isfolder(o.outdir), mkdir(o.outdir); end
png = fullfile(char(java.io.File(o.outdir).getCanonicalPath()), ['extremes_' label '.png']);
exportgraphics(f, png, 'Resolution', 120);
fprintf('Wrote %s\n', png);
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));  c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
end
c = dir(fullfile(root, '**', ['sweep_*_' name]));  c = c([c.isdir]);
if numel(c) ~= 1, error('locate_extremes: %d folders match "%s"', numel(c), name); end
d = fullfile(c.folder, c.name);
end

function v = rd_(f, names)
for k = 1:numel(names)
    try, v = ncread(f, names{k}); return; catch, end
end
error('locate_extremes: none of {%s} in %s', strjoin(names, ', '), f);
end
