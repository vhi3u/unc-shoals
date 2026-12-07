function p = hatteras_ideal_3d(varargin)
% HATTERAS_IDEAL_3D  the idealized Cape Hatteras / Diamond Shoals bottom beside the real one
%
%   p = hatteras_ideal_3d()                      fit to GEBCO, then draw
%   p = hatteras_ideal_3d('fit', false)          draw hatteras_ideal's defaults
%   p = hatteras_ideal_3d('p', struct('L', 7))   override parameters (no fit)
%
% Reads GEBCO 2026 (filled south of 35 N from GEBCO 2024), smoothed 1 km, as
% ~/Documents/MATLAB/shoal_stuff/diamond_shoals_3d.m does, in km east/north of
% the cape point. Fits the parameters of hatteras_ideal.m (the shape is set
% in the shoal's frame: s along the axis at 132.5 deg, n across it) by least
% squares over the shelf, with the real bottom cut at the model floor
% (z_deep, -50 m). Draws:
%   <outdir>/hatteras_ideal_3d.png/.fig   real and idealized side by side, the
%       style of diamond_shoals_3d (150x, isobaths -5 -10 -15 -20 -30)
%   <outdir>/hatteras_ideal_profiles.png  along the axis, across it, and
%       normal to each coast: real against idealized
% The idealized bottom meets the land at z = 0 (no minimum depth).
% Returns the parameters.

here = fileparts(mfilename('fullpath'));
ip = inputParser;
addParameter(ip, 'file', fullfile(here, '..', 'GEBCO_27_Nov_2026_00de4bdb7f16', 'gebco_2026_n36.0095_s35.007_w-76.0_e-75.0.nc'));
addParameter(ip, 'file_south', '/Users/victornguyen/Documents/MATLAB/nc-bathy/nc-bathy/GEBCO_26_Jun_2025_4b48b3ff1762/gebco_2024_n36.5345_s33.9037_w-76.6066_e-73.5451.nc');
addParameter(ip, 'cape', [-75.525078, 35.221512]);
addParameter(ip, 'axis_az', 132.5);
addParameter(ip, 'xlim', [-38 42]);                  % km east of the cape
addParameter(ip, 'ylim', [-40 35]);                  % km north of the cape
addParameter(ip, 'vexag', 150);
addParameter(ip, 'zfloor', -60);
addParameter(ip, 'fit', true);
addParameter(ip, 'p', struct());
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
addParameter(ip, 'view', [35 32]);
parse(ip, varargin{:});
o = ip.Results;

% ── real bottom, km east/north of the cape ───────────────────────────────
lon0 = o.cape(1); lat0 = o.cape(2);
kx = 6371 * cosd(lat0) * pi / 180; ky = 6371 * pi / 180;
xe = o.xlim(1):0.25:o.xlim(2); yn = o.ylim(1):0.25:o.ylim(2);
[XE, YN] = meshgrid(xe, yn);
LON = lon0 + XE / kx; LAT = lat0 + YN / ky;
Zr = sample_(o.file, LON, LAT, kx, ky);
if isfile(o.file_south)
    Z2 = sample_(o.file_south, LON, LAT, kx, ky);
    Zr(isnan(Zr)) = Z2(isnan(Zr));
end
% shoal frame
es = [sind(o.axis_az) cosd(o.axis_az)]; en = [sind(o.axis_az - 90) cosd(o.axis_az - 90)];
S = XE * es(1) + YN * es(2); N = XE * en(1) + YN * en(2);

% ── parameters ───────────────────────────────────────────────────────────
p = hatteras_ideal();
for f = fieldnames(o.p)', p.(f{1}) = o.p.(f{1}); end
if o.fit && isempty(fieldnames(o.p))
    names = {'z_sh', 'L', 's_b', 'w_b', 'slope', 's_tip', 'taper', 'sigma', 'half_angle'};   % z_c = z_0 = 0: no step at the coast
    Zc = max(Zr, p.z_deep);                              % the real bottom, cut at the model floor
    use = abs(S) <= 35 & abs(N) <= 40 & Zr < 0 & ~isnan(Zr) & S <= 30;
    pf = p; pf.z_min = -inf;
    cost = @(x) sqrt(mean((hatteras_ideal(S(use), N(use), set_(pf, names, x)) - Zc(use)) .^ 2));
    x0 = cellfun(@(f) p.(f), names);
    x = fminsearch(cost, x0, optimset('MaxFunEvals', 6000, 'MaxIter', 6000, 'Display', 'off'));
    p = set_(p, names, x);
    fprintf('fit over %d points: rms %.2f m (defaults %.2f m)\n', nnz(use), cost(x), cost(x0));
end
fprintf('parameters:\n');
for f = fieldnames(p)', fprintf('  %-10s %8.2f\n', f{1}, p.(f{1})); end
Zi = hatteras_ideal(S, N, p);
sh = Zr > -30 & Zr < 0 & ~isnan(Zr) & Zi < 0;
fprintf('over the real shelf (0 > z > -30 m): rms ideal - real %.2f m, mean %.2f m\n', ...
        sqrt(mean((Zi(sh) - Zr(sh)) .^ 2)), mean(Zi(sh) - Zr(sh)));

% ── 3D, side by side ─────────────────────────────────────────────────────
f = figure('Color', 'w', 'Position', [40 40 1900 800], 'Name', 'Hatteras: real and idealized');
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
draw_(nexttile(tl), XE, YN, Zr, o, 'GEBCO (smoothed 1 km)', S, N, p);
draw_(nexttile(tl), XE, YN, Zi, o, sprintf('idealized (hatteras\\_ideal.m), continuous to z = 0'), S, N, p);
title(tl, sprintf('Cape Hatteras and Diamond Shoals, real and idealized: vertical exaggeration %dx, deeper than %d m drawn at %d m', ...
                  o.vexag, -o.zfloor, o.zfloor), 'FontWeight', 'bold');
if ~isfolder(o.outdir), mkdir(o.outdir); end
exportgraphics(f, fullfile(o.outdir, 'hatteras_ideal_3d.png'), 'Resolution', 130);
savefig(f, fullfile(o.outdir, 'hatteras_ideal_3d.fig'), 'compact');
fprintf('Wrote %s (.png, .fig)\n', fullfile(o.outdir, 'hatteras_ideal_3d'));

% ── profiles ─────────────────────────────────────────────────────────────
g = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1500 850]);
tg = tiledlayout(g, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
Fr = griddedInterpolant({yn, xe}, Zr); Fi = griddedInterpolant({yn, xe}, Zi);
toxy = @(s, n) deal(s * es(1) + n * en(1), s * es(2) + n * en(2));
sv = -5:0.1:30;
[xa, ya] = toxy(sv, 0 * sv); prof_(nexttile(tg), sv, Fr(ya, xa), Fi(ya, xa), 's along the axis (km)', 'along the shoal axis');
nv = -30:0.1:30;
for sc = [3 8 13 18]
    [xa, ya] = toxy(sc + 0 * nv, nv);
    prof_(nexttile(tg), nv, Fr(ya, xa), Fi(ya, xa), 'n across (km, + toward the north coast)', sprintf('across the shoal, s = %g km', sc));
end
% normal to the north coast (east-facing), 25 km north of the cape
dv = 0:0.1:25;
[xc0, yc0] = deal(0, 25);
ax = nexttile(tg); hold(ax, 'on');
plot(ax, dv, Fr(yc0 + 0 * dv, xc0 + dv), 'k-', 'LineWidth', 1.2, 'DisplayName', 'real, 25 km N, going east');
plot(ax, dv, Fi(yc0 + 0 * dv, xc0 + dv), 'r-', 'LineWidth', 1.2, 'DisplayName', 'idealized');
plot(ax, dv, Fr(-dv, -25 + 0 * dv), 'k--', 'LineWidth', 1.2, 'DisplayName', 'real, 25 km W, going south');
plot(ax, dv, Fi(-dv, -25 + 0 * dv), 'r--', 'LineWidth', 1.2, 'DisplayName', 'idealized');
grid(ax, 'on'); box(ax, 'on'); ylim(ax, [-40 2]); legend(ax, 'Location', 'southwest');
xlabel(ax, 'km from x = 0 / y = 0 line'); ylabel(ax, 'z (m)'); title(ax, 'away from the coasts');
title(tg, 'Real (black, GEBCO smoothed 1 km) and idealized (red, with the model''s 5 m minimum)');
exportgraphics(g, fullfile(o.outdir, 'hatteras_ideal_profiles.png'), 'Resolution', 120); close(g);
fprintf('Wrote %s\n', fullfile(o.outdir, 'hatteras_ideal_profiles.png'));
end

function p = set_(p, names, x)
for k = 1:numel(names), p.(names{k}) = x(k); end
end

function prof_(ax, x, zr, zi, xl, ttl)
hold(ax, 'on');
plot(ax, x, zr, 'k-', 'LineWidth', 1.2, 'DisplayName', 'real');
plot(ax, x, zi, 'r-', 'LineWidth', 1.2, 'DisplayName', 'idealized');
grid(ax, 'on'); box(ax, 'on'); ylim(ax, [-55 2]);
xlabel(ax, xl); ylabel(ax, 'z (m)'); title(ax, ttl); legend(ax, 'Location', 'southwest');
end

function draw_(ax, X, Y, Zg, o, ttl, S, N, p)
hold(ax, 'on');
land = Zg >= 0;
Zp = max(Zg, o.zfloor); Zp(land) = 0;
cm = depth_cmap_();
idx = round(1 + (size(cm, 1) - 1) * (Zp - o.zfloor) / (0 - o.zfloor));
idx = min(max(idx, 1), size(cm, 1));
RGB = reshape(cm(idx, :), [size(Zp) 3]);
sand = reshape([0.82 0.74 0.58], 1, 1, 3);
RGB(repmat(land, 1, 1, 3)) = repmat(sand, nnz(land), 1, 1);
hs = surf(ax, X, Y, Zp, RGB, 'EdgeColor', 'none', 'FaceColor', 'interp');
for lev = [-5 -10 -15 -20 -30]
    Cm = contourc(X(1, :), Y(:, 1), Zg, [lev lev]);
    k = 1;
    while k < size(Cm, 2)
        npt = Cm(2, k); xy = Cm(:, k+1:k+npt); k = k + npt + 1;
        if npt < 15, continue; end
        plot3(ax, xy(1, :), xy(2, :), lev * ones(1, npt) + 0.3, 'k-', 'LineWidth', 0.5);
    end
end
sa = (0:0.25:p.s_tip)';
xa = sa * sind(132.5); ya = sa * cosd(132.5);
za = interp2(X, Y, Zp, xa, ya) + 0.5;
plot3(ax, xa, ya, za, 'm-', 'LineWidth', 3);
plot3(ax, 0, 0, 1, 'kp', 'MarkerSize', 16, 'MarkerFaceColor', 'y');
colormap(ax, cm); clim(ax, [o.zfloor 0]);
daspect(ax, [1 1 1 / o.vexag * 1000]);
axis(ax, 'tight'); zlim(ax, [o.zfloor 5]);
view(ax, o.view);
lighting(ax, 'gouraud'); camlight(ax, 'headlight'); material(hs, 'dull');
xlabel(ax, 'km east of the cape'); ylabel(ax, 'km north of the cape'); zlabel(ax, 'z (m)');
title(ax, ttl); grid(ax, 'on'); box(ax, 'on');
end

function Z = sample_(f, LON, LAT, kx, ky)
lon = double(ncread(f, 'lon')); lat = double(ncread(f, 'lat'));
Z0 = double(ncread(f, 'elevation'));
if size(Z0, 1) == numel(lon), Z0 = Z0'; end
i = lon >= min(LON(:)) - 0.1 & lon <= max(LON(:)) + 0.1;
j = lat >= min(LAT(:)) - 0.1 & lat <= max(LAT(:)) + 0.1;
lon = lon(i); lat = lat(j); Z0 = Z0(j, i);
Z0 = smooth_nan_(Z0, 1 / ((lon(2) - lon(1)) * kx), 1 / ((lat(2) - lat(1)) * ky));
Z = interp2(lon, lat, Z0, LON, LAT);
end

function Zs = smooth_nan_(Z, sx, sy)
kx = -ceil(3 * sx):ceil(3 * sx); ky = (-ceil(3 * sy):ceil(3 * sy))';
K = exp(-ky .^ 2 / (2 * sy ^ 2)) * exp(-kx .^ 2 / (2 * sx ^ 2));
ok = ~isnan(Z); Z0 = Z; Z0(~ok) = 0;
Zs = conv2(Z0, K, 'same') ./ conv2(double(ok), K, 'same'); Zs(~ok) = NaN;
end

function cm = depth_cmap_()
c = [0.05 0.10 0.30; 0.10 0.30 0.60; 0.15 0.55 0.75; 0.40 0.75 0.75; 0.75 0.90 0.80; 0.97 0.95 0.80];
cm = interp1(linspace(0, 1, size(c, 1)), c, linspace(0, 1, 256));
end
