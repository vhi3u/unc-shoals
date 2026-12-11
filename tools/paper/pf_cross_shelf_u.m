function pf_cross_shelf_u(varargin)
% pf_cross_shelf_u(...)   paper figure: time-mean cross-shelf velocity, bathymetry sweeps
%
% One row per bathymetry sweep (crest depth Z_s, shoal length L_s, shelf
% depth Z_sh; c.sweeps), one map per run: the depth-averaged cross-shelf
% velocity ubar = (1/H) int u dz over c.span (cm/s, > 0 offshore), with
% isobaths (5, 10, 20, 30, 40 m) and the shelf-break export gate (dashed).
% All maps share one colour scale. Right column: the depth-integrated
% cross-shelf transport per unit length, U = int u dz (m^2/s), against y
% along x = 'x_line' (default the shelf-break gate, 47.5 km), for each run
% (colour; PS_R black) and the cape-only twins (gray dashed). Integrated over
% y between the strips, U gives Q_sb,net; its positive part, the offshore
% export.
% Options: as ps_config, and 'x_line' (km, default the run's jet_xs).
% Writes pf_cross_shelf_u.png/.pdf.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'x_line', []); parse(ip, varargin{:});
c = ps_config(varargin{:}); S = ps_style();
sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls', 'Zsh'}));
F = cell(numel(sw), 3); TW = cell(numel(sw), 3);
for k = 1:numel(sw)
    for m = 1:numel(sw(k).labels)
        F{k, m} = try_(c, sw(k).labels{m}); TW{k, m} = try_(c, sw(k).twins{m});
    end
end
have = F(~cellfun(@isempty, F));
if isempty(have), error('pf_cross_shelf_u: no run of the bathymetry sweeps could be read'); end
cl = prctile(abs(cell2mat(cellfun(@(q) q.ubar(isfinite(q.ubar)), have(:), 'UniformOutput', false))), 99.5) * 100;

f = figure('Color', 'w', 'Position', [40 40 1500 1550], 'Visible', 'off');
tl = tiledlayout(f, numel(sw), 4, 'TileSpacing', 'compact', 'Padding', 'compact');
n = 0;
for k = 1:numel(sw)
    col = S.seq(3);
    for m = 1:3
        ax = nexttile(tl); n = n + 1;
        q = F{k, m};
        if isempty(q), axis(ax, 'off'); text(ax, 0.5, 0.5, [sw(k).labels{m} ': missing'], 'Units', 'normalized', 'HorizontalAlignment', 'center'); continue; end
        [~, s] = ps_value(q.r, sw(k).key);
        xl = xline_(q, ip.Results.x_line);
        ps_map(ax, q, 100 * q.ubar, S, 'cmap', S.balance, 'clim', [-cl cl], 'x_line', xl, ...
               'ylabels', m == 1, 'xlabels', k == numel(sw), 'title', s, 'letter', char('a' + n - 1), 'strip', c.strip);
    end
    cb = colorbar(ax); cb.FontSize = S.fs_cb; cb.Label.String = sprintf('\\langleu\\rangle_z, days %g-%g (cm s^{-1})', c.span); cb.Label.FontSize = S.fs_cb;
    % transport at x_line against y
    ax = nexttile(tl); hold(ax, 'on'); n = n + 1;
    tw_done = {};
    for m = 1:3
        q = F{k, m}; if isempty(q), continue; end
        xl = xline_(q, ip.Results.x_line); [~, i] = min(abs(q.x / 1e3 - xl));
        cc = col(m, :); lw = S.lw; if strcmp(q.label, c.ref), cc = S.ref; lw = 2.4; end
        [~, s] = ps_value(q.r, sw(k).key);
        plot(ax, q.U(i, :), q.y / 1e3, '-', 'Color', cc, 'LineWidth', lw, 'DisplayName', s);
        t = TW{k, m};
        if ~isempty(t) && ~ismember(t.label, tw_done)
            tw_done{end + 1} = t.label; %#ok<AGROW>
            plot(ax, t.U(i, :), t.y / 1e3, '--', 'Color', S.cape, 'LineWidth', 1.4, ...
                 'DisplayName', strrep(strrep(t.label, 'PS_', ''), '_', ' '));
        end
    end
    xline(ax, 0, '-', 'Color', [0.5 0.5 0.5], 'HandleVisibility', 'off');
    yline(ax, q.r.y0 / 1e3, ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
    ylim(ax, [c.strip, q.r.Ly / 1e3 - c.strip]);
    ps_axes(ax, S, 'xlabel', ternary_(k == numel(sw), '\int u dz (m^2 s^{-1})', ''), 'letter', char('a' + n - 1), ...
            'title', sprintf('x = %.1f km', xl));
    set(ax, 'YTickLabel', [], 'XAxisLocation', 'bottom');
    pbaspect(ax, [0.75 1 1]);
    legend(ax, 'Location', 'northeast', 'FontSize', S.fs_small, 'Box', 'off');
end
ps_save(f, c, 'pf_cross_shelf_u', S);
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_cross_shelf_u: %s skipped (%s)\n', label, err.message); end
end

function xl = xline_(q, user)
if isempty(user), xl = q.r.x_line / 1e3; else, xl = user; end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
