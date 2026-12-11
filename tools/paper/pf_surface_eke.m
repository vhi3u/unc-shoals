function pf_surface_eke(varargin)
% pf_surface_eke(...)   paper figure: surface EKE for the bathymetry sweeps
%
% Layout as pf_cross_shelf_u: one row per bathymetry sweep (Z_s, L_s, Z_sh),
% one map per run, of the surface EKE rebuilt over c.span,
%     EKE = 1/2 [ (mean<uu> - mean<u>^2) + (mean<vv> - mean<v>^2) ]
% at the top level (cm^2/s^2), pmkmp 'swtth' as vishoals' KE, one shared
% scale. Right column: its alongshore profile, the mean over x < 47.5 km
% (the shelf), against y; cape-only twins gray dashed.
% 'scale': 'linear' (default) or 'log' (log10 colour scale, 'decades' below
% the shared 99.5th percentile, default 3).
% Writes pf_surface_eke.png/.pdf or pf_surface_eke_log.png/.pdf.
% Options: as ps_config, 'scale', 'decades'.

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'scale', 'linear'); addParameter(ip, 'decades', 3);
parse(ip, varargin{:}); o = ip.Results; islog = strcmp(o.scale, 'log');
c = ps_config(varargin{:}); S = ps_style();
sw = c.sweeps(ismember({c.sweeps.key}, {'Zs', 'Ls', 'Zsh'}));
F = cell(numel(sw), 3); TW = cell(numel(sw), 3);
for k = 1:numel(sw)
    for m = 1:numel(sw(k).labels)
        F{k, m} = try_(c, sw(k).labels{m}); TW{k, m} = try_(c, sw(k).twins{m});
    end
end
have = F(~cellfun(@isempty, F));
if isempty(have), error('pf_surface_eke: no run of the bathymetry sweeps could be read'); end
allE = cell2mat(cellfun(@(q) q.eke_s(isfinite(q.eke_s)), have(:), 'UniformOutput', false)) * 1e4;
top = prctile(allE, 99.5);
if islog, cl = [log10(top) - o.decades, log10(top)]; else, cl = [0 top]; end
tr = @(E) ternary_(islog, log10(max(E, 10 ^ cl(1))), E);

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
        ps_map(ax, q, tr(q.eke_s * 1e4), S, 'cmap', S.ke, 'clim', cl, 'x_line', q.r.x_line / 1e3, ...
               'ylabels', m == 1, 'xlabels', k == numel(sw), 'title', s, 'letter', char('a' + n - 1), 'strip', c.strip);
    end
    cb = colorbar(ax); cb.FontSize = S.fs_cb; cb.Label.FontSize = S.fs_cb;
    cb.Label.String = sprintf('surface EKE, days %g-%g (cm^2 s^{-2})', c.span);
    if islog
        tk = ceil(cl(1)):floor(cl(2)); cb.Ticks = tk;
        cb.TickLabels = arrayfun(@(e) sprintf('10^{%d}', e), tk, 'UniformOutput', false);
    end
    ax = nexttile(tl); hold(ax, 'on'); n = n + 1;
    tw_done = {};
    for m = 1:3
        q = F{k, m}; if isempty(q), continue; end
        cc = col(m, :); lw = S.lw; if strcmp(q.label, c.ref), cc = S.ref; lw = 2.4; end
        [~, s] = ps_value(q.r, sw(k).key);
        plot(ax, prof_(q), q.y / 1e3, '-', 'Color', cc, 'LineWidth', lw, 'DisplayName', s);
        t = TW{k, m};
        if ~isempty(t) && ~ismember(t.label, tw_done)
            tw_done{end + 1} = t.label; %#ok<AGROW>
            plot(ax, prof_(t), t.y / 1e3, '--', 'Color', S.cape, 'LineWidth', 1.4, ...
                 'DisplayName', strrep(strrep(t.label, 'PS_', ''), '_', ' '));
        end
    end
    if islog, set(ax, 'XScale', 'log'); end
    yline(ax, q.r.y0 / 1e3, ':', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
    ylim(ax, [c.strip, q.r.Ly / 1e3 - c.strip]);
    ps_axes(ax, S, 'xlabel', ternary_(k == numel(sw), 'EKE, x < 47.5 km (cm^2 s^{-2})', ''), ...
            'letter', char('a' + n - 1), 'title', 'shelf mean');
    set(ax, 'YTickLabel', []); pbaspect(ax, [0.75 1 1]);
    legend(ax, 'Location', 'northeast', 'FontSize', S.fs_small, 'Box', 'off');
end
ps_save(f, c, ['pf_surface_eke' ternary_(islog, '_log', '')], S);
end

function p = prof_(q)
ix = q.x < q.r.x_line;
p = mean(q.eke_s(ix, :), 1, 'omitnan') * 1e4;
end

function q = try_(c, label)
q = [];
if isempty(label), return; end
try, q = ps_fields(c, label); catch err, fprintf('pf_surface_eke: %s skipped (%s)\n', label, err.message); end
end

function out = ternary_(cnd, a, b), if cnd, out = a; else, out = b; end, end
