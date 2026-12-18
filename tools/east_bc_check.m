function east_bc_check(varargin)
% east_bc_check(...)   what does the open east boundary do? (src/sweep/east_bc_test.jl)
%
% For each run, from its surface snapshots (top_*.nc), away from the y strips
% (y = ylo .. yhi): the rms Rossby number Ro = zeta/f and the y-mean surface v
% and T in a band at the east boundary (x > Lx - band) and in the interior
% (x = xin), every 'every' snapshots. Eddies made at the boundary show as
% Ro_b >> Ro_i; a wind-driven v fought at the boundary as v_b far from v_i; a
% front as T_b - T_i. Figure: the last snapshot's surface Ro per run (top) and
% the y-mean surface v(x) (bottom). Writes plots/east_bc_check_<name>.png.
%
%   east_bc_check                                   % every run of east_bc_test
%   east_bc_check('runs', {'EB_Wm05', 'EB_Wm05_py'})
%   east_bc_check('cluster', 'sponge_test', 'runs', {'ST_Wm05_ek_dx250_Lx75'})
% Options: 'root' (sweep_output; default scratch on Derecho, else the repo's),
% 'cluster' ('east_bc_test'), 'runs' (labels; default every run folder),
% 'band' (km, 8), 'xin' ([35 55] km), 'ylo'/'yhi' (25 / Ly - 25 km),
% 'every' (snapshots between printed rows, 8 = 2 days), 'name' (png suffix),
% 'skip' (km at x = Lx left out of the band, 1: the edge column's Ro is a
% one-cell stripe under a zero-gradient boundary and says nothing about the flow).

here = fileparts(mfilename('fullpath'));
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
ip = inputParser;
addParameter(ip, 'root', root0);
addParameter(ip, 'cluster', 'east_bc_test');
addParameter(ip, 'runs', {});
addParameter(ip, 'band', 8);
addParameter(ip, 'xin', [35 55]);
addParameter(ip, 'ylo', 25);
addParameter(ip, 'yhi', []);
addParameter(ip, 'every', 8);
addParameter(ip, 'name', '');
addParameter(ip, 'skip', 1);
parse(ip, varargin{:}); o = ip.Results;

cdir = fullfile(o.root, o.cluster);
runs = o.runs; if ischar(runs), runs = {runs}; end
if isempty(runs)
    d = dir(fullfile(cdir, 'sweep_*')); d = d([d.isdir]);
    runs = regexprep({d.name}, '^sweep_\d+_', '');
end
if isempty(o.name), o.name = o.cluster; end

nr = numel(runs); R = cell(nr, 1);
fprintf('\neast_bc_check (%s): surface, y-mean over the interior y range\n', o.cluster);
for k = 1:nr
    d = dir(fullfile(cdir, ['sweep_*_' runs{k}]));
    if isempty(d), fprintf('  %s: no run folder under %s\n', runs{k}, cdir); continue; end
    rd = fullfile(d(1).folder, d(1).name);
    ft = dir(fullfile(rd, 'top_*.nc'));
    if isempty(ft), fprintf('  %s: no top_*.nc\n', runs{k}); continue; end
    f = fullfile(rd, ft(1).name);
    iv = ncinfo(f, 'Ro'); xn = iv.Dimensions(1).Name; yn = iv.Dimensions(2).Name; tn = iv.Dimensions(end).Name;
    x = double(ncread(f, xn)) / 1e3; y = double(ncread(f, yn)) / 1e3; t = double(ncread(f, tn)) / 86400;
    nt = numel(t); Lx = max(x); Ly = max(y);
    yhi = o.yhi; if isempty(yhi), yhi = Ly - 25; end
    iy = y >= o.ylo & y <= yhi;
    ib = x >= Lx - o.band & x <= Lx - o.skip; ii = x >= o.xin(1) & x <= o.xin(2);
    rd_ = @(v, n) squeeze(double(ncread(f, v, [1 1 1 n], [Inf Inf 1 1])));
    fprintf('\n  %s   (boundary band x = %.0f-%.1f km, interior x = %g-%g km, y = %.0f-%.0f km)\n', ...
            runs{k}, Lx - o.band, max(x(ib)), o.xin, min(y(iy)), max(y(iy)));
    fprintf('  %6s %8s %8s %9s %9s %9s %9s\n', 'day', 'Ro_b', 'Ro_i', 'v_b', 'v_i', 'T_b-T_i', 'max|Ro|b');
    for n = [1:o.every:nt, nt * (mod(nt - 1, o.every) ~= 0)]
        if n == 0, continue; end
        Ro = rd_('Ro', n); v = rd_('v_c', n); T = rd_('T', n);
        Ro(T == 0) = NaN; v(T == 0) = NaN; T(T == 0) = NaN;          % land
        a = Ro(ib, iy); b = Ro(ii, iy);
        fprintf('  %6.1f %8.3f %8.3f %+9.4f %+9.4f %+9.3f %9.2f\n', t(n), rms_(a), rms_(b), ...
                mean(v(ib, iy), 'all', 'omitnan'), mean(v(ii, iy), 'all', 'omitnan'), ...
                mean(T(ib, iy), 'all', 'omitnan') - mean(T(ii, iy), 'all', 'omitnan'), max(abs(a(:))));
    end
    R{k} = struct('label', runs{k}, 'x', x, 'y', y, 'Ro', Ro, 'vbar', mean(v(:, iy), 2, 'omitnan'), 't', t(nt));
end
fprintf(['\n  Ro_b, Ro_i: rms Ro at the boundary band and in the interior; v_b, v_i: mean surface v (m/s);\n' ...
         '  T_b - T_i: mean surface T difference (C); max|Ro|b: largest |Ro| in the band.\n']);

R = R(~cellfun(@isempty, R)); nr = numel(R);
if nr == 0, return; end
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 420 * nr 1100]);
tl = tiledlayout(fig, 3, nr, 'TileSpacing', 'compact', 'Padding', 'compact');
cm = interp1([0 0.5 1], [0.13 0.30 0.62; 0.97 0.97 0.97; 0.70 0.09 0.17], linspace(0, 1, 255));
for k = 1:nr
    ax = nexttile(tl, k, [2 1]);
    imagesc(ax, R{k}.x, R{k}.y, R{k}.Ro'); axis(ax, 'xy'); axis(ax, 'image');
    colormap(ax, cm); clim(ax, [-1 1]);
    title(ax, sprintf('%s, day %.1f', R{k}.label, R{k}.t), 'Interpreter', 'none', 'FontWeight', 'normal');
    xlabel(ax, 'x (km)'); if k == 1, ylabel(ax, 'y (km)'); end
    if k == nr, cb = colorbar(ax); cb.Label.String = 'Ro'; end
    set(ax, 'FontSize', 18);
    ax = nexttile(tl, 2 * nr + k);
    plot(ax, R{k}.x, R{k}.vbar, 'k-', 'LineWidth', 1.5); grid(ax, 'on');
    xlabel(ax, 'x (km)'); if k == 1, ylabel(ax, 'y-mean surface v (m/s)'); end
    xlim(ax, [0 max(R{k}.x)]); set(ax, 'FontSize', 18);
end
outdir = fullfile(here, '..', 'plots'); if ~isfolder(outdir), mkdir(outdir); end
png = fullfile(outdir, ['east_bc_check_' o.name '.png']);
exportgraphics(fig, png, 'Resolution', 110); close(fig);
fprintf('Wrote %s\n', png);
end

function r = rms_(a)
r = sqrt(mean(a(:) .^ 2, 'omitnan'));
end
