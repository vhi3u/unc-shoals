function [T, M] = carolina_shoals(varargin)
% CAROLINA_SHOALS  how long and how tall are the cape shoals of the Carolinas?
%
%   T = carolina_shoals()
%   [T, M] = carolina_shoals()   M(c): each real shoal's trace (s, za, P, az0)
%                                and its smoothed bottom (Zc on yn x xe, km
%                                from the cape point)
%
% Measures Diamond (Cape Hatteras), Cape Lookout and Frying Pan (Cape Fear)
% Shoals from GEBCO 2026 (32-36 N, 79-74 W), smoothed 1 km as hatteras_ideal_3d
% does, and the model's capeprofile bottom (capeprofile_bottom.m) at crest
% lengths 5, 10 and 17 km with the same method, so the real numbers read
% directly as model knobs. For each:
%   the crest   traced from the cape point: a start azimuth (the shallowest
%               straight line over s = 1-12 km, searched +-40 deg about a hint),
%               then 0.25 km steps that follow the shallowest point sideways,
%               the heading smoothed over 2 km and kept within 30 deg of the
%               start; s is distance along it
%   Zs          crest depth 2 and 3 km off the point
%   relief(s)   the crest above the flanking shelf: the median water depth
%               8-15 km to each side, across the local heading; the shallower
%               side (a deep slope on one side does not count as relief)
%   L_end       where the shoal ends: the relief past its peak falls below 2 m
%               and stays there for 3 km. In the model L_end = crest_length +
%               ~5 km (the taper), so crest_length ~ L_end minus the model's
%               offset (the table gives it).
%   z_end       crest depth at L_end
%   relief_mid  relief at L_end / 2 (the shoal's height); relief_max its peak
%   sigma       Gaussian width across the crest at L_end / 2
%   Zsh_mid     flanking shelf depth at L_end / 2
% Writes <outdir>/carolina_shoals.png (map, crest profile, cross-section per
% real shoal) and returns the table.

here = fileparts(mfilename('fullpath'));
ip = inputParser;
addParameter(ip, 'file', fullfile(here, '..', 'GEBCO_01_Dec_2026_a0dfba029c18', 'gebco_2026_n36.0_s32.0_w-79.0_e-74.0.nc'));
out0 = fullfile(here, '..', '..', 'unc-shoals-output'); if ~isfolder(out0), out0 = fullfile(here, '..', 'plots'); end
addParameter(ip, 'outdir', out0);
addParameter(ip, 'smooth_km', 1);
addParameter(ip, 'model_Ls', [5 10 17]);
parse(ip, varargin{:});
o = ip.Results;

%           name                     point (lon, lat)        start hint (deg)
capes = {'Diamond (Cape Hatteras)',  [-75.5251 35.2215],     132.5; ...
         'Cape Lookout Shoals',      [-76.5370 34.5830],     160; ...
         'Frying Pan (Cape Fear)',   [-77.9606 33.8373],     165};

lon = double(ncread(o.file, 'lon')); lat = double(ncread(o.file, 'lat'));
Z = double(ncread(o.file, 'elevation'));
if size(Z, 1) == numel(lon), Z = Z'; end                 % lat x lon

f = figure('Color', 'w', 'Position', [30 30 1700 1250], 'Name', 'Carolina cape shoals');
tl = tiledlayout(f, size(capes, 1), 3, 'TileSpacing', 'compact', 'Padding', 'compact');
rows = {}; M = struct('name', {}, 'm', {}, 'Zc', {}, 'xe', {}, 'yn', {});
for c = 1:size(capes, 1)
    p0 = capes{c, 2};
    kx = 6371 * cosd(p0(2)) * pi / 180; ky = 6371 * pi / 180;
    i = lon > p0(1) - 0.7 & lon < p0(1) + 0.7; j = lat > p0(2) - 0.6 & lat < p0(2) + 0.6;
    xe = (lon(i) - p0(1)) * kx; yn = (lat(j) - p0(2)) * ky;
    Zc = smooth_(Z(j, i), o.smooth_km / ((lon(2) - lon(1)) * kx), o.smooth_km / ((lat(2) - lat(1)) * ky));
    Zc(Zc > 0) = 0;
    m = measure_(griddedInterpolant({yn, xe}, Zc), capes{c, 3}, 40);
    rows(end+1, :) = row_(capes{c, 1}, m); %#ok<AGROW>
    M(c) = struct('name', capes{c, 1}, 'm', m, 'Zc', Zc, 'xe', xe, 'yn', yn);
    draw_(tl, xe, yn, Zc, m, capes{c, 1});
end
% the model, measured the same way (east = x - cape_length, north = y - y0)
p = capeprofile_bottom();
xe = -30:0.25:45; yn = -45:0.25:45; [XE, YN] = meshgrid(xe, yn);
for L = o.model_Ls
    q = p; q.crest_length = L;
    m = measure_(griddedInterpolant({yn, xe}, capeprofile_bottom(XE + q.cape_length, YN + q.y0, q)), 90, 0);
    rows(end+1, :) = row_(sprintf('model, crest_length %g km', L), m); %#ok<AGROW>
end
T = cell2table(rows, 'VariableNames', {'shoal', 'start_deg', 'z_s2', 'z_s3', 'L_end_km', 'z_end', ...
                                       'relief_mid', 'relief_max', 'sigma_km', 'Zsh_mid'});
disp(T);
title(tl, sprintf(['Cape shoals of the Carolinas, GEBCO 2026 smoothed %g km: the crest traced from the point (red); ' ...
                   'L_{end}: the relief over the flanking shelf stays below 2 m'], o.smooth_km), 'FontWeight', 'bold');
png = fullfile(o.outdir, 'carolina_shoals.png');
exportgraphics(f, png, 'Resolution', 100);
fprintf('Wrote %s\n', png);
end

function r = row_(name, m)
r = {name, m.az0, m.zs2, m.zs3, m.Lend, m.zend, m.rmid, m.rmax, m.sigma, m.zsh};
end

function m = measure_(F, hint, search)
% F({north, east}) in km; the cape point at (0, 0)
zat = @(e, n) F(n, e);
line_ = @(a, s) zat(s * sind(a), s * cosd(a));
azs = hint + (-search:0.5:search); sc = 1:0.25:12;
[~, k] = max(arrayfun(@(a) mean(line_(a, sc)), azs)); m.az0 = azs(k);
% the point: the last land along that line within 6 km
sv = -6:0.1:6; za = line_(m.az0, sv);
kl = find(za >= -0.25, 1, 'last'); s0 = 0; if ~isempty(kl), s0 = sv(kl); end
% trace the crest
ds = 0.25; ns = round(50 / ds) + 1;
P = zeros(ns, 2); A = zeros(ns, 1);
P(1, :) = s0 * [sind(m.az0) cosd(m.az0)]; A(1) = m.az0;
lat_ = -0.3:0.02:0.3;
for k = 2:ns
    a = A(k - 1); d = [sind(a) cosd(a)]; nrm = [sind(a - 90) cosd(a - 90)];
    c = P(k - 1, :) + ds * d;
    zl = zat(c(1) + lat_ * nrm(1), c(2) + lat_ * nrm(2));
    [~, kb] = max(zl); P(k, :) = c + lat_(kb) * nrm;
    kk = max(1, k - 8); v = P(k, :) - P(kk, :);
    an = atan2d(v(1), v(2)); if k <= 4, an = m.az0; end
    A(k) = m.az0 + max(-30, min(30, mod(an - m.az0 + 180, 360) - 180));
end
s = (0:ns - 1)' * ds;
za = zat(P(:, 1), P(:, 2));
nf = [-15:0.5:-8, 8:0.5:15];
zf = nan(ns, 1);                                   % the shallower flank's median water depth
for k = 1:ns
    nrm = [sind(A(k) - 90) cosd(A(k) - 90)];
    zs_ = nan(1, 2);
    for sd = 1:2
        n_ = nf((1:numel(nf) / 2) + (sd - 1) * numel(nf) / 2);
        zn = zat(P(k, 1) + n_ * nrm(1), P(k, 2) + n_ * nrm(2)); zn = zn(zn < -0.5);
        if numel(zn) >= 4, zs_(sd) = median(zn); end
    end
    zf(k) = max(zs_, [], 'omitnan');
end
rel = za - zf;
[m.rmax, kp] = max(rel .* (s > 0 & s < 40));
low = rel < 2 | isnan(rel); ke = [];
for k = kp:ns - 12
    if all(low(k:k + 12)), ke = k; break; end
end
if isempty(ke), ke = ns; end
m.Lend = s(ke); m.zend = za(ke);
m.zs2 = interp1(s, za, 2); m.zs3 = interp1(s, za, 3);
[~, km] = min(abs(s - m.Lend / 2));
m.rmid = rel(km); m.zsh = zf(km);
nrm = [sind(A(km) - 90) cosd(A(km) - 90)];
m.nv = -20:0.1:20; m.zx = zat(P(km, 1) + m.nv * nrm(1), P(km, 2) + m.nv * nrm(2));
m.sigma = halfwidth_(m.nv, m.zx - m.zsh, m.rmid / 2) / 1.1774;
m.s = s; m.za = za; m.zf = zf; m.P = P; m.ke = ke; m.km = km;
end

function draw_(tl, xe, yn, Zc, m, name)
ax = nexttile(tl); hold(ax, 'on');
contourf(ax, xe, yn, max(Zc, -100), [-100 -50 -40 -30 -20 -15 -10 -5 -0.25], 'LineStyle', 'none');
contour(ax, xe, yn, Zc, [-5 -10 -15 -20 -30 -50], 'k-', 'LineWidth', 0.4);
contour(ax, xe, yn, Zc, [-0.25 -0.25], 'k-', 'LineWidth', 1.6);
colormap(ax, flipud(parula(8))); clim(ax, [-100 0]);
plot(ax, m.P(1:m.ke, 1), m.P(1:m.ke, 2), 'r-', 'LineWidth', 2.5);
plot(ax, m.P(m.ke:end, 1), m.P(m.ke:end, 2), 'r:', 'LineWidth', 1);
plot(ax, m.P(1, 1), m.P(1, 2), 'rp', 'MarkerFaceColor', 'y', 'MarkerSize', 13);
axis(ax, 'equal'); xlim(ax, [-30 40]); ylim(ax, [-45 30]); grid(ax, 'on'); box(ax, 'on');
xlabel(ax, 'km east'); ylabel(ax, 'km north');
title(ax, sprintf('%s: L_{end} %.1f km (red)', name, m.Lend));

ax = nexttile(tl); hold(ax, 'on');
plot(ax, m.s, m.za, 'k-', 'LineWidth', 2, 'DisplayName', 'crest');
plot(ax, m.s, m.zf, 'b-', 'LineWidth', 1.2, 'DisplayName', 'flanking shelf (8-15 km each side)');
xline(ax, m.Lend, 'r--', sprintf('L_{end} %.1f km', m.Lend), 'HandleVisibility', 'off');
grid(ax, 'on'); box(ax, 'on'); xlim(ax, [0 50]); ylim(ax, [-60 2]);
xlabel(ax, 's along the crest from the cape point (km)'); ylabel(ax, 'z (m)'); legend(ax, 'Location', 'southwest');
title(ax, sprintf('crest %.1f m at 3 km, %.1f m at L_{end}; relief %.1f m at L_{end}/2', m.zs3, m.zend, m.rmid));

ax = nexttile(tl); hold(ax, 'on');
plot(ax, m.nv, m.zx, 'k-', 'LineWidth', 2, 'DisplayName', sprintf('s = %.1f km', m.s(m.km)));
plot(ax, m.nv, m.zsh + m.rmid * exp(-m.nv .^ 2 / (2 * m.sigma ^ 2)), 'r--', 'LineWidth', 1.2, ...
     'DisplayName', sprintf('Gaussian, \\sigma %.1f km', m.sigma));
yline(ax, m.zsh, 'b-', sprintf('shelf %.1f m', m.zsh), 'HandleVisibility', 'off');
grid(ax, 'on'); box(ax, 'on'); xlim(ax, [-20 20]); ylim(ax, [-40 2]);
xlabel(ax, 'n across the crest (km)'); ylabel(ax, 'z (m)'); legend(ax, 'Location', 'southwest');
title(ax, sprintf('across the shoal at L_{end}/2 (s = %.1f km)', m.s(m.km)));
end

function hw = halfwidth_(n, lift, half)
kr = find(n > 0 & lift < half, 1); kl = find(n < 0 & lift < half, 1, 'last');
if isempty(kr) || isempty(kl), hw = NaN; return; end
hw = (n(kr) - n(kl)) / 2;
end

function Zs = smooth_(Z, sx, sy)
kx = -ceil(3 * sx):ceil(3 * sx); ky = (-ceil(3 * sy):ceil(3 * sy))';
K = exp(-ky .^ 2 / (2 * sy ^ 2)) * exp(-kx .^ 2 / (2 * sx ^ 2));
ok = ~isnan(Z); Z0 = Z; Z0(~ok) = 0;
Zs = conv2(Z0, K, 'same') ./ conv2(double(ok), K, 'same'); Zs(~ok) = NaN;
end
