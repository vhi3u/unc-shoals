function pf_ratio_window(varargin)
% pf_ratio_window(...)   C_BC / C_BT against the length of the averaging
% window, the windows all ending on the run's last day (days end-L to end),
% one line per run.
%
% For each window: the time means and eddy moments over the window
% (ps_energy_maps, as pf_energy_maps), then C_BT and C_BC averaged over the
% shelf (x < x_line, between the y strips, wet), and their ratio. The log
% lists C_BT, C_BC and the ratio per run and window.
% Options: as ps_config, and
%   'runs'      labels (default the cluster's reference; the 100-day shelf_ref runs:
%               {'SH_ramp10_Zs5_Ls40_sig5_dx500_100d', 'SH_ramp10_Zs5_Ls40_sig5_dx250_100d'}, cluster shelf_ref;
%               a run that cannot be read is skipped)
%   'lengths'   window lengths, days (default 10:10:80, i.e. back to day 20 of a
%               100-day run; lengths under 5 days or reaching before day 0 are dropped)
% Writes pf_ratio_window_<cluster>.png.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {});
addParameter(ip, 'lengths', 10:10:80);
parse(ip, varargin{:}); o = ip.Results;
c0 = ps_config(varargin{:}); S = ps_style();
if isempty(o.runs), o.runs = {c0.ref}; end

R = struct('label', {}, 'dx', {}, 'L', {}, 'bt', {}, 'bc', {}, 'tend', {});
for k = 1:numel(o.runs)
    try
        r = ps_run(c0, o.runs{k});
    catch err
        fprintf('pf_ratio_window: %s skipped (%s)\n', o.runs{k}, err.message); continue
    end
    tend = round(r.t(end));
    L = o.lengths(o.lengths >= 5 & o.lengths <= tend);   % at least one 5-day average
    if isempty(L), fprintf('pf_ratio_window: %s skipped (ends on day %g)\n', o.runs{k}, tend); continue, end
    bt = nan(size(L)); bc = nan(size(L));
    for j = 1:numel(L)
        c = c0; c.span = [tend - L(j), tend];
        c.cache = fullfile(fileparts(c.root), 'paper_cache', c.cluster, sprintf('span%g-%g', c.span));
        if ~isfolder(c.cache), mkdir(c.cache); end
        m = ps_energy_maps(c, o.runs{k});
        [X, Y] = ndgrid(m.x, m.y);
        sh = X < m.r.x_line & Y >= c.strip * 1e3 & Y <= max(m.y) - c.strip * 1e3 & m.h > 0;
        bt(j) = 1e3 * mean(m.CBT(sh), 'omitnan'); bc(j) = 1e3 * mean(m.CBC(sh), 'omitnan');
    end
    R(end + 1) = struct('label', o.runs{k}, 'dx', r.dx, 'L', L, 'bt', bt, 'bc', bc, 'tend', tend); %#ok<AGROW>
end
if isempty(R), error('pf_ratio_window: none of the runs could be read'); end

fprintf('\npf_ratio_window: shelf means (x < x_line, between the strips), windows ending on the last day\n');
for k = 1:numel(R)
    fprintf('  %s (ends day %g)\n  %8s %10s %10s %8s\n', R(k).label, R(k).tend, 'days', 'C_BT', 'C_BC', 'BC/BT');
    for j = 1:numel(R(k).L)
        fprintf('  %3g-%-4g %10.5f %10.5f %8.2f\n', R(k).tend - R(k).L(j), R(k).tend, R(k).bt(j), R(k).bc(j), R(k).bc(j) / R(k).bt(j));
    end
end
fprintf('  (conversions mW/m^2)\n');

f = figure('Visible', 'off', 'Color', 'w', 'Units', 'pixels', 'Position', [100 100 900 600]);
ax = axes(f); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
col = lines(numel(R));
for k = 1:numel(R)
    plot(ax, R(k).L, R(k).bc ./ R(k).bt, '-o', 'Color', col(k, :), 'LineWidth', S.lw, ...
         'MarkerSize', S.ms, 'MarkerFaceColor', col(k, :), ...
         'DisplayName', sprintf('dx = %g m', R(k).dx));
end
yline(ax, 1, '--', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
yl = ylim(ax); ylim(ax, [0, max(yl(2), 1.2)]);
set(ax, 'FontSize', S.fs_ax, 'LineWidth', S.lw_box);
xlabel(ax, 'Averaging window (days, ending on the last day)', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
ylabel(ax, 'C_{BC} / C_{BT}', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
legend(ax, 'Location', 'best', 'FontSize', S.fs_text, 'Box', 'off');
ps_save(f, c0, ['pf_ratio_window_' c0.cluster], S);
end
