function pf_transport_res(varargin)
% pf_transport_res(...)   cross-shelf transport against y along x = 'x_line',
% one panel per run (default the shelf_ref reference at 250 m, then 500 m).
%
% From the time-mean u over c.span (default days 40-50; the mean of the
% time_avg_3d windows), at the grid column nearest x_line, wet cells only:
%   net       U(y)  = int u dz                    (m^2/s, > 0 offshore)
%   offshore  U+(y) = int max(u, 0) dz            (positive velocities only,
%                                                  cell by cell in y and z)
% and, summed over y between the relaxation strips (c.strip at each y end;
% the domain length Ly from the run's settings),
%   Q_net = int U dy,  Q_off = int U+ dy          (mSv, in the legend and log).
% Only y between the strips is shown.
% Options: as ps_config, and
%   'runs'     labels, one panel each, top to bottom
%   'x_line'   km (default 60)
% Writes pf_transport_res_<cluster>.png (and _days<from>-<to> when the span
% is not the default 40-50).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {'SH_ramp10_Zs5_Ls40_sig5_dx250', 'SH_ramp10_Zs5_Ls40_sig5_dx500'});
addParameter(ip, 'x_line', 60);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
tag = ['_' c.cluster];
if ~isequal(c.span, [40 50]), tag = sprintf('%s_days%g-%g', tag, c.span); end

n = numel(o.runs);
P = struct('y', {}, 'in', {}, 'U', {}, 'Up', {}, 'dx', {}, 'xl', {}, 'Ly', {}, 'Qnet', {}, 'Qoff', {}, 'days', {});
for k = 1:n
    r = ps_run(c, o.runs{k});
    [~, i] = min(abs(r.x - o.x_line * 1e3));
    ny = numel(r.y); nz = numel(r.z);
    nu = pick_(r.favg, {'u_c', 'u'});
    rd = @(name, m) squeeze(double(ncread(r.favg, name, [i 1 1 m], [1 ny nz 1])));   % (ny, nz)
    u = zeros(ny, nz); T = zeros(ny, nz);
    for m = r.use(:)'
        u = u + rd(nu, m) / numel(r.use); T = T + rd('T', m) / numel(r.use);
    end
    u(T == 0) = 0;                                  % land and dry cells
    dz = reshape(r.dz, 1, []);
    P(k).y = r.y / 1e3; P(k).U = sum(u .* dz, 2); P(k).Up = sum(max(u, 0) .* dz, 2);
    P(k).dx = r.dx; P(k).xl = r.x(i) / 1e3; P(k).Ly = r.Ly / 1e3; P(k).days = r.days;
    in = P(k).y >= c.strip & P(k).y <= P(k).Ly - c.strip; P(k).in = in;
    P(k).Qnet = sum(P(k).U(in)) * r.dy / 1e3;       % m^3/s -> mSv
    P(k).Qoff = sum(P(k).Up(in)) * r.dy / 1e3;
end

fprintf('\npf_transport_res: x = %g km, y %g-%g km (between the strips), mSv\n', o.x_line, c.strip, P(1).Ly - c.strip);
fprintf('  %-32s %8s %8s %8s\n', 'run', 'days', 'Q_off', 'Q_net');
for k = 1:n
    fprintf('  %-32s %3g-%-4g %8.2f %8.2f\n', o.runs{k}, P(k).days, P(k).Qoff, P(k).Qnet);
end

lim = 1e-3;
for k = 1:n, lim = max([lim; abs(P(k).U(P(k).in)); P(k).Up(P(k).in)]); end
lim = lim * 1.1;
f = figure('Visible', 'off', 'Color', 'w', 'Units', 'pixels', 'Position', [100 100 1000 450 * n]);
t = tiledlayout(f, n, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:n
    ax = nexttile(t); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
    yline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'HandleVisibility', 'off');
    plot(ax, P(k).y(P(k).in), P(k).U(P(k).in), 'k-', 'LineWidth', S.lw, ...
         'DisplayName', sprintf('Net, Q_{net} = %.1f mSv', P(k).Qnet));
    plot(ax, P(k).y(P(k).in), P(k).Up(P(k).in), '-', 'Color', [0.80 0.25 0.10], 'LineWidth', S.lw, ...
         'DisplayName', sprintf('Offshore, Q_{off} = %.1f mSv', P(k).Qoff));
    xlim(ax, [c.strip, P(k).Ly - c.strip]); ylim(ax, [-lim lim]);
    set(ax, 'FontSize', S.fs_ax, 'LineWidth', S.lw_box);
    title(ax, sprintf('dx = %g m, x = %.1f km, days %g-%g', P(k).dx, P(k).xl, P(k).days), 'FontSize', S.fs_title);
    ylabel(ax, 'Transport (m^2 s^{-1})', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
    legend(ax, 'Location', 'southwest', 'FontSize', S.fs_text, 'Box', 'off');
    if k == n, xlabel(ax, 'y (km)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
    else, ax.XTickLabel = {}; end
end
ps_save(f, c, ['pf_transport_res' tag], S);
end

function name = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
name = names{find(ismember(names, have), 1)};
end
