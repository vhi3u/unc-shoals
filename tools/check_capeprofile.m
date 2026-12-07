function T = check_capeprofile(nc, outdir)
% CHECK_CAPEPROFILE  do the capeprofile bathymetry's sweep knobs do what they say?
%
%   T = check_capeprofile('plots/check_capeprofile.nc')
%
% Reads tools/check_capeprofile.jl's cases (one knob varied at a time from
% the defaults) and measures, for each:
%   z(s=3)     the crest 3 km off the point (Zs, past the shoulder)
%   z(end)     the crest at s = crest_length (tip_depth)
%   L_half     how far out the shoal reaches: s where its lift above the
%              cape-only bottom has fallen to half its value at the crest end
%              (expect crest_length + taper_length / 2)
%   hw         half-width at half height of the lift across the axis at
%              s = 8 km (expect 1.1774 sigma)
%   relief     the lift on the axis at s = 8 km (crest above the cape-only bottom)
%   shelf      the bottom at x = 25 km, y = 140 km, far from the cape (Zsh)
% Writes <outdir>/check_capeprofile.png: axis and cross-axis profiles per knob.

if nargin < 2, outdir = fileparts(nc); end
x = double(ncread(nc, 'x')) / 1e3; y = double(ncread(nc, 'y')) / 1e3;
y0 = double(ncreadatt(nc, '/', 'y0')) / 1e3; xc = double(ncreadatt(nc, '/', 'cape_length')) / 1e3;
info = ncinfo(nc); names = setdiff({info.Variables.Name}, {'x', 'y'}, 'stable');
[~, j0] = min(abs(y - y0));
d = struct('Zs', 0, 'tip_depth', -14.8, 'crest_length', 17e3, 'taper_length', 5.6e3, 'sigma', 4.4e3, 'Zsh', -26.3);

rd = @(v) double(ncread(nc, v));
twin = @(zsh) twin_(nc, names, zsh);
rows = {};
for k = 1:numel(names)
    v = names{k};
    if startsWith(v, 'noshoal'), continue; end
    p = d; a = ncinfo(nc, v);
    for t = {a.Attributes.Name}
        if isfield(p, t{1}), p.(t{1}) = double(ncreadatt(nc, v, t{1})); end
    end
    Z = rd(v); Zc = rd(twin(p.Zsh));
    lift = Z - Zc;
    za = Z(:, j0); la = lift(:, j0);
    s = x - xc;
    cl = p.crest_length / 1e3;
    z3 = interp1(s, za, 3); zend = interp1(s, za, cl);
    lend = interp1(s, la, cl);
    k2 = find(s > cl & la < lend / 2, 1);
    Lh = s(k2);
    [~, i8] = min(abs(s - 8));
    lc = lift(i8, :); [lm, jm] = max(lc);
    hw = (find(lc(jm:end) < lm / 2, 1) - 1 + find(fliplr(lc(1:jm)) < lm / 2, 1) - 1) / 2 * (y(2) - y(1));
    [~, ix] = min(abs(x - 25)); [~, iy] = min(abs(y - 140));
    shelf = Z(ix, iy);
    rows(end+1, :) = {strrep(ncreadatt(nc, v, 'long_name'), '_', ' '), ...
        z3, zend, p.tip_depth, Lh, cl + p.taper_length / 2e3, hw, 1.1774 * p.sigma / 1e3, lm, shelf, p.Zsh}; %#ok<AGROW>
end
T = cell2table(rows, 'VariableNames', {'case', 'z_s3', 'z_end', 'tip_depth', 'L_half', 'L_expect', ...
                                       'hw', 'hw_expect', 'relief_s8', 'shelf', 'Zsh'});
disp(T);

% ── plots: one row per knob, the axis and the cross-section at s = 8 km ──
knobs = {'Zs', 'sigma', 'Zsh'};   % the cape, the crest length and the tip depth are fixed
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1500 1500]);
tl = tiledlayout(f, numel(knobs), 2, 'TileSpacing', 'compact', 'Padding', 'compact');
[~, i8] = min(abs(x - xc - 8));
for q = 1:numel(knobs)
    vs = names(startsWith(names, [knobs{q} '_']));
    a1 = nexttile(tl); hold(a1, 'on'); a2 = nexttile(tl); hold(a2, 'on');
    Zc = rd('noshoal');
    plot(a1, x, Zc(:, j0), 'k:', 'LineWidth', 1.2, 'DisplayName', 'cape only');
    plot(a2, y, Zc(i8, :), 'k:', 'LineWidth', 1.2, 'DisplayName', 'cape only');
    for k = 1:numel(vs)
        Z = rd(vs{k}); lab = strrep(ncreadatt(nc, vs{k}, 'long_name'), '_', '\_');
        plot(a1, x, Z(:, j0), 'LineWidth', 1.4, 'DisplayName', lab);
        plot(a2, y, Z(i8, :), 'LineWidth', 1.4, 'DisplayName', lab);
    end
    xlim(a1, [20 60]); ylim(a1, [-52 1]); xlim(a2, y0 + [-25 25]); ylim(a2, [-40 1]);
    grid(a1, 'on'); grid(a2, 'on'); box(a1, 'on'); box(a2, 'on');
    xlabel(a1, 'x (km)'); xlabel(a2, 'y (km)'); ylabel(a1, 'z (m)'); ylabel(a2, 'z (m)');
    title(a1, sprintf('%s: along the axis (y = %g km)', strrep(knobs{q}, '_', '\_'), y0));
    title(a2, sprintf('%s: across, x = %g km (8 km off the point)', strrep(knobs{q}, '_', '\_'), x(i8)));
    legend(a1, 'Location', 'southwest'); legend(a2, 'Location', 'southwest');
end
title(tl, 'capeprofile bathymetry: one knob at a time from the defaults (the GEBCO fit)');
png = fullfile(outdir, 'check_capeprofile.png');
exportgraphics(f, png, 'Resolution', 110); close(f);
fprintf('Wrote %s\n', png);
end

function v = twin_(nc, names, zsh)
% the cape-only case with the same shelf depth
v = 'noshoal';
for k = 1:numel(names)
    if ~startsWith(names{k}, 'noshoal_'), continue; end
    a = ncreadatt(nc, names{k}, 'Zsh');
    if abs(a - zsh) < 1e-6, v = names{k}; end
end
end
