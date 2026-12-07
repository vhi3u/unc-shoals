function T = cape_transport(runs, varargin)
% T = cape_transport(runs, ...)
%
% How much does the SHOAL add to the cross-shelf (offshore) transport, in
% runs that also have a land cape? Every cape run has both, and the cape on
% its own sticks out into the jet, narrows the shelf, and can push water
% offshore with no shoal at all. So each cape+shoal run is compared with its
% cape-only twin (params_cape_noshoal.toml, Zs = tip_depth = h_deep):
%
%     shoal contribution = (cape + shoal) - (cape only)
%
% WHERE IT IS MEASURED. Through the shelf break, the line x = jet_xs
% (cape_length + break_distance: 47 km in the DSN runs), which is straight
% along the whole coast in the diamond bathymetry. It lies just offshore of
% the shoal's end (crest to 42 km, taper to 45 km), so it counts water that
% has actually left the shelf. (calc_Q_EKE's default, x = 40 km, cuts
% across the shoal itself in these runs.) Over y between the two 20 km
% sponge strips, split into zones along the coast:
%     upstream   south strip .. y0 - b        (b = the cape's half-base)
%     cape S     y0 - b .. y0                 (upstream flank of the cape)
%     cape N     y0 .. y0 + b                 (lee flank, where the shoal ends)
%     lee        y0 + b .. north strip
% u > 0 is offshore.
%
% WHAT IT MEASURES, from time_avg_3d_*.nc (10-day means) over the last
% 'last' days, after the wake has flushed the domain:
%   Q_tgt     the TARGET alongshore transport over the shelf (x < x_line):
%             v∞(x), the imposed inflow profile, through the wet section at
%             y = y_up. The same in both runs of a pair, so the yardstick for
%             every percentage.
%   Q_shelf   the measured alongshore shelf transport at y = y_up. It can
%             differ from Q_tgt, and between a pair: the shoal blocks the
%             flow and diverts some of it offshore as far as 30 km upstream.
%   Q_net     net offshore transport through the line, and per zone.
%   frac      Q_net / Q_tgt: the shelf transport's net export (< 0: net
%             onshore, e.g. where the coast turns back in the cape's lee).
%   Q_out     gross offshore part: the integral of q(y) where q > 0.
%   Q_upper   net offshore transport above z_split (shelf depth, Zsh).
%   EKE       depth-mean eddy kinetic energy on the line: all fluctuations
%             over the window (<uu> - <u>^2 etc. over the 10-day records).
%   F_T'      eddy heat flux through the line, int int <u'T'> dz dy, in
%             C m^3/s. Eddies can carry heat (and shelf water) offshore with
%             no net volume flux, which Q_net does not see.
%
% runs: an N x 2 cell of {cape+shoal, cape-only} pairs, or a 1-D cell of
% single runs (then no differences). Labels, folders, cluster/label, or full
% paths, as in inflow_diagnostics.
%   cape_transport({'DSN_cape_v020_N2x38_bt_os', 'DSN_cape_v020_N2x38_ns';
%                   'DSN_cape_v020_N2x6_bt_os',  'DSN_cape_v020_N2x6_ns'})
%
% Options:
%   'root'     sweep_output root (default: derecho scratch, or ../sweep_output)
%   'x_line'   offshore line, km (default: jet_xs from the metadata)
%   'y_up'     upstream section for Q_shelf, km (default 30)
%   'last'     days at the end averaged (default 30)
%   'strip'    sponge strip width at each y end, km (default 20)
%   'z_split'  depth splitting upper and lower layers, m (default: Zsh)
%   'name'     figure name (default: the run labels joined)
%
% JET RUNS (gs_v > 0): where the Gulf Stream-like jet actually sits, from
% the time-mean v at four sections (upstream y_up, the cape tip, the end of
% the lee flank, mid-lee): peak, core x, the inshore half-peak edge, the
% core's shift from where it was set and the edge's distance from the shelf
% break, against the imposed v∞(x); plus v(x, z) with isotherms upstream and
% mid-lee (plots/cape_transport_jet_<name>.png). Q_tgt includes the jet.
%
% Returns a table, one row per run. Prints it and the pair differences;
% writes plots/cape_transport_<name>.png and one map figure per pair,
% plots/cape_transport_map_<label>.png.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'x_line', []);
addParameter(ip, 'y_up', 30);
addParameter(ip, 'last', 30);
addParameter(ip, 'strip', 20);
addParameter(ip, 'z_split', []);
addParameter(ip, 'name', '');
parse(ip, varargin{:});
o = ip.Results;
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if isvector(runs) && size(runs, 2) ~= 2, runs = runs(:); end
paired = size(runs, 2) == 2;
np = size(runs, 1);

R = cell(size(runs));
for k = 1:numel(runs)
    R{k} = one_run_(find_run_(runs{k}, o.root), o);
end

% ── per-run table ────────────────────────────────────────────────────────
rr = R';  rr = rr(:);                       % pair by pair: shoal, no-shoal, ...
zn = {'upstream', 'cape S', 'cape N', 'lee'};
lab = cellfun(@(r) r.label, rr, 'UniformOutput', false);
col = @(f) cellfun(f, rr);
T = table(col(@(r) r.has_shoal), col(@(r) r.v0), col(@(r) r.Q_tgt / 1e3), col(@(r) r.Q_shelf / 1e3), ...
          col(@(r) r.Q_net / 1e3), col(@(r) r.Q_net / r.Q_tgt), col(@(r) r.Q_out / 1e3), ...
          col(@(r) r.Qz(1) / 1e3), col(@(r) r.Qz(2) / 1e3), col(@(r) r.Qz(3) / 1e3), col(@(r) r.Qz(4) / 1e3), ...
          col(@(r) r.Q_upper / 1e3), col(@(r) r.EKE), col(@(r) r.FT), ...
          'RowNames', lab, 'VariableNames', {'shoal', 'v0', 'Q_tgt_mSv', 'Q_shelf_mSv', 'Q_net_mSv', 'frac', 'Q_out_mSv', ...
          'Q_upstream', 'Q_capeS', 'Q_capeN', 'Q_lee', 'Q_upper_mSv', 'EKE', 'FT_eddy'});

r1 = rr{1};
fprintf('\nOffshore transport through x = %.1f km (shelf break), y = %g-%g km, last %g days\n', ...
        r1.x_line / 1e3, o.strip, r1.Ly / 1e3 - o.strip, o.last);
fprintf('%-30s %5s %5s %8s %8s %8s %6s %8s | %8s %8s %8s %8s | %8s %9s %9s\n', 'run', 'shoal', 'v0', 'Q_tgt', 'Q_shelf', 'Q_net', 'frac', ...
        'Q_out', zn{:}, 'Q_upper', 'EKE', 'F_T''');
fprintf('%s\n', repmat('-', 1, 159));
for k = 1:numel(rr)
    r = rr{k};
    fprintf('%-30s %5d %5.3f %8.2f %8.2f %8.3f %5.1f%% %8.3f | %8.3f %8.3f %8.3f %8.3f | %8.3f %9.2e %9.2e\n', r.label, r.has_shoal, r.v0, ...
            r.Q_tgt / 1e3, r.Q_shelf / 1e3, r.Q_net / 1e3, 100 * r.Q_net / r.Q_tgt, r.Q_out / 1e3, r.Qz / 1e3, r.Q_upper / 1e3, r.EKE, r.FT);
end
fprintf(['\nQ_* in mSv (1e3 m^3/s), u > 0 offshore. Q_tgt / Q_shelf: target (v_inf) / measured alongshore transport\n' ...
         'inshore of the line at y = %g km. frac = Q_net / Q_tgt. Q_out: gross offshore (q > 0 only). Q_upper: above z = %g m.\n' ...
         'Zones (km): upstream %g-%g, cape S %g-%g, cape N %g-%g, lee %g-%g.\n' ...
         'EKE: depth-mean on the line (m^2/s^2). F_T'': eddy heat flux, int int <u''T''> dz dy (C m^3/s).\n'], ...
        o.y_up, r1.z_split, r1.zones([1 2 2 3 3 4 4 5]) / 1e3);
yn = cellfun(@(r) r.zones(end), rr);
if any(abs(yn - yn(1)) > 1)
    fprintf('NOTE: the runs differ in length. Each uses its own line end and lee zone:\n');
    for k = 1:numel(rr), fprintf('    %-30s y = %g-%.0f km\n', rr{k}.label, rr{k}.zones(1) / 1e3, rr{k}.zones(end) / 1e3); end
    fprintf('    Compare Q_net and the lee zone across runs of different length with care.\n');
end

if paired
    fprintf('\nShoal contribution = (cape + shoal) - (cape only)\n');
    fprintf('%-30s %9s %10s %9s | %8s %8s %8s %8s | %8s %9s %9s\n', 'pair', 'dQ_net', 'dQ/Q_tgt', 'dQ_out', zn{:}, 'dQ_upper', 'dEKE', 'dF_T''');
    fprintf('%s\n', repmat('-', 1, 132));
    for p = 1:np
        a = R{p, 1}; b = R{p, 2};
        if ~a.has_shoal || b.has_shoal
            warning('cape_transport: pair %d is {%s, %s}; expected {with shoal, without}', p, a.label, b.label);
        end
        fprintf('%-30s %9.3f %9.1f%% %9.3f | %8.3f %8.3f %8.3f %8.3f | %8.3f %9.2e %9.2e\n', a.label, ...
                (a.Q_net - b.Q_net) / 1e3, 100 * (a.Q_net - b.Q_net) / a.Q_tgt, (a.Q_out - b.Q_out) / 1e3, ...
                (a.Qz - b.Qz) / 1e3, (a.Q_upper - b.Q_upper) / 1e3, a.EKE - b.EKE, a.FT - b.FT);
    end
    fprintf('dQ/Q_tgt: the shoal''s extra net export as a share of the target shelf transport.\n\n');
end

% ── the jet's position ───────────────────────────────────────────────────
J = R(cellfun(@(r) r.gs(1) > 0, R));
J = J(:);
if ~isempty(J)
    snm = {'upstream', 'cape tip', 'lee flank', 'mid lee'};
    fprintf(['Gulf Stream jet position: depth-mean time-mean v, last %g days. Core: x of the peak offshore\n' ...
             'of the shelf break; edge: inshore half-peak point. Imposed: v∞(x) as set.\n\n'], o.last);
    fprintf('%-30s %-10s %8s %8s %10s %8s %8s %10s %8s\n', 'run', 'section', 'y (km)', 'peak', 'core (km)', 'edge', ...
            'shift', 'edge-break', 'v_break');
    fprintf('%s\n', repmat('-', 1, 109));
    for k = 1:numel(J)
        r = J{k};
        fprintf('%-30s %-10s %8s %8.3f %10.1f %8.1f %8s %10.1f %8.3f\n', r.label, 'imposed', '-', r.pk0, r.xc0 / 1e3, ...
                r.xe0 / 1e3, '-', (r.xe0 - r.x_line) / 1e3, r.vb0);
        for q = 1:numel(r.sec)
            c = r.sec(q);
            fprintf('%-30s %-10s %8.0f %8.3f %10.1f %8.1f %+8.1f %10.1f %8.3f\n', '', snm{q}, c.y / 1e3, c.pk, c.xc / 1e3, ...
                    c.xe / 1e3, (c.xc - r.xc0) / 1e3, (c.xe - r.x_line) / 1e3, c.vb);
        end
    end
    fprintf(['peak, v_break in m/s. shift: core x minus the imposed core. edge-break: the inshore half-peak\n' ...
             'edge''s distance offshore of the shelf break (km); 0: half-peak speeds reach the break.\n' ...
             'v_break: depth-mean v at the shelf break (the shelf inflow v0 is %.3f).\n\n'], J{1}.v0);
end

% ── summary figure ───────────────────────────────────────────────────────
% One colour per pair (fixed order), solid = with shoal, dashed = cape only.
pal = double([0x25 0x7d 0xe0; 0xf4 0x72 0x30; 0x00 0xb8 0x94; 0xf2 0xa6 0x00; ...
              0xee 0x7f 0xac; 0x00 0x8a 0x17; 0x6a 0x4c 0xe2; 0xec 0x46 0x47]) / 255;
if np > size(pal, 1), error('cape_transport: at most %d pairs per figure', size(pal, 1)); end
ink2 = [0.4 0.4 0.4];
f = figure('Color', 'w', 'Position', [50 50 2100 1000], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
sty = {'-', '--'};
legtxt = {'with shoal', 'cape only'};

ax = nexttile(tl); prep_(ax, r1, o);
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.yk, r.q, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'DisplayName', r.label);
    end
end
yline(ax, 0, 'Color', ink2, 'HandleVisibility', 'off');
ylabel(ax, 'q (m^2 s^{-1})');
title(ax, sprintf('offshore transport per metre of coast through x = %.0f km', r1.x_line / 1e3));
legend(ax, 'Location', 'best', 'Interpreter', 'none');

ax = nexttile(tl); prep_(ax, r1, o);
if paired
    for p = 1:np
        plot(ax, R{p,1}.yk, R{p,1}.q - R{p,2}.q, '-', 'Color', pal(p,:), 'LineWidth', 2, 'DisplayName', R{p,1}.label);
    end
    yline(ax, 0, 'Color', ink2, 'HandleVisibility', 'off');
    ylabel(ax, '\Delta q (m^2 s^{-1})');
    title(ax, 'shoal contribution: (cape + shoal) - (cape only)');
    legend(ax, 'Location', 'best', 'Interpreter', 'none');
else
    text(ax, 0.5, 0.5, 'no pairs given', 'Units', 'normalized', 'HorizontalAlignment', 'center', 'Color', ink2);
end

ax = nexttile(tl); prep_(ax, r1, o);
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.yk, 100 * r.cum / r.Q_tgt, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
    end
end
ylabel(ax, '% of Q_{tgt}');
title(ax, 'cumulative offshore export from the south strip');
add_style_key_(ax, sty(1:size(runs, 2)), legtxt(1:size(runs, 2)), ink2);

ax = nexttile(tl); prep_(ax, r1, o);
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.yk, r.eke, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
    end
end
ylabel(ax, 'EKE (m^2 s^{-2})');
title(ax, 'depth-mean EKE on the line');
add_style_key_(ax, sty(1:size(runs, 2)), legtxt(1:size(runs, 2)), ink2);

ax = nexttile(tl); prep_(ax, r1, o);
for p = 1:np
    for s = 1:size(runs, 2)
        r = R{p, s};
        plot(ax, r.yk, r.ft, sty{s}, 'Color', pal(p,:), 'LineWidth', 2, 'HandleVisibility', 'off');
    end
end
yline(ax, 0, 'Color', ink2, 'HandleVisibility', 'off');
ylabel(ax, '\int <u''T''> dz (C m^2 s^{-1})');
title(ax, 'eddy heat flux through the line');
add_style_key_(ax, sty(1:size(runs, 2)), legtxt(1:size(runs, 2)), ink2);

% net export per zone: grouped bars, one group per zone
ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2);
if paired
    B = cell2mat(cellfun(@(a, b) (a.Qz - b.Qz)' / a.Q_tgt * 100, R(:,1), R(:,2), 'UniformOutput', false)')';
    ttl = 'shoal contribution per zone, % of Q_{tgt}';
    bl = cellfun(@(r) r.label, R(:,1), 'UniformOutput', false);
else
    B = cell2mat(cellfun(@(r) r.Qz(:)' / r.Q_tgt * 100, R(:), 'UniformOutput', false));
    ttl = 'net export per zone, % of Q_{tgt}';
    bl = cellfun(@(r) r.label, R(:), 'UniformOutput', false);
end
hb = bar(ax, 1:4, B', 'grouped', 'EdgeColor', 'w', 'LineWidth', 1.5);
for p = 1:numel(hb), hb(p).FaceColor = pal(min(p, size(pal, 1)), :); hb(p).DisplayName = bl{p}; end
yline(ax, 0, 'Color', ink2, 'HandleVisibility', 'off');
set(ax, 'XTick', 1:4, 'XTickLabel', zn);
ylabel(ax, '%');
title(ax, ttl);
legend(ax, 'Location', 'best', 'Interpreter', 'none');

if isempty(o.name)
    o.name = strjoin(cellfun(@(r) r.label, R(:, 1)', 'UniformOutput', false), '__');
    if numel(o.name) > 120, o.name = o.name(1:120); end
end
title(tl, sprintf('Cross-shelf transport at the shelf break, cape runs (last %g days)', o.last), 'FontWeight', 'bold');
outdir = fullfile(here, '..', 'plots');
if ~isfolder(outdir), mkdir(outdir); end
png = fullfile(outdir, ['cape_transport_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);

% ── maps, one figure per pair ────────────────────────────────────────────
if paired
    for p = 1:np
        map_pair_(R{p,1}, R{p,2}, o, outdir);
    end
end
if ~isempty(J)
    jet_figure_(J, o, fullfile(outdir, ['cape_transport_jet_' o.name '.png']));
end
end

function jet_figure_(J, o, png)
% one row per jet run: depth-mean v(x) at the four sections against the
% imposed v∞(x); time-mean v(x, z) with isotherms upstream and mid-lee
n = numel(J);
pal = double([0x25 0x7d 0xe0; 0xf4 0x72 0x30; 0x00 0xb8 0x94; 0xee 0x7f 0xac]) / 255;
ink2 = [0.4 0.4 0.4];
snm = {'upstream', 'cape tip', 'lee flank', 'mid lee'};
f = figure('Color', 'w', 'Position', [50 50 2100 430 * n + 80], 'Visible', 'off');
tl = tiledlayout(f, n, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
cv = max(cellfun(@(r) max(abs(cell2mat(arrayfun(@(c) c.V(:), r.sec(:), 'UniformOutput', false))), [], 'omitnan'), J));
for k = 1:n
    r = J{k};
    ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
    set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', ink2, 'YColor', ink2);
    plot(ax, r.xk, r.vinf, '--', 'Color', [0.1 0.1 0.1], 'LineWidth', 2, 'DisplayName', 'imposed v_\infty');
    for q = 1:numel(r.sec)
        plot(ax, r.xk, r.sec(q).vdm, '-', 'Color', pal(q, :), 'LineWidth', 2, ...
             'DisplayName', sprintf('%s, y = %.0f km', snm{q}, r.sec(q).y / 1e3));
    end
    xline(ax, r.x_line / 1e3, ':', 'shelf break', 'Color', ink2, 'HandleVisibility', 'off');
    if r.Le > 0
        xline(ax, (r.Lx - r.Le) / 1e3, ':', 'east sponge', 'Color', ink2, 'HandleVisibility', 'off');
    end
    xlabel(ax, 'x (km, offshore)'); ylabel(ax, 'depth-mean v (m s^{-1})');
    title(ax, sprintf('%s: jet set at %.0f km (%.2f m/s, w = %.0f km)', r.label, r.gs(2) / 1e3, r.gs(1), r.gs(3) / 1e3), ...
          'Interpreter', 'none');
    legend(ax, 'Location', 'northwest');
    for q = [1 4]
        c = r.sec(q);
        ax = nexttile(tl);
        pcolor(ax, r.xk, r.zk, c.V'); shading(ax, 'flat');
        colormap(ax, diverging_()); clim(ax, [-1 1] * cv);
        hold(ax, 'on');
        if any(isfinite(c.T(:)))
            contour(ax, r.xk, r.zk, c.T', 8, 'k', 'LineWidth', 0.6);
        end
        xline(ax, r.x_line / 1e3, ':', 'Color', ink2);
        xline(ax, r.gs(2) / 1e3, '--', 'Color', [0.2 0.2 0.2]);
        set(ax, 'Color', [0.75 0.75 0.75], 'Layer', 'top', 'TickDir', 'out');
        xlabel(ax, 'x (km)'); ylabel(ax, 'z (m)');
        title(ax, sprintf('time-mean v, %s (y = %.0f km); isotherms, dashed: set core', snm{q}, c.y / 1e3));
        cb = colorbar(ax); cb.Label.String = 'v (m s^{-1})';
    end
end
title(tl, sprintf('Where the Gulf Stream jet sits, last %g days', o.last), 'FontWeight', 'bold');
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

% ═════════════════════════════════════════════════════════════════════════

function prep_(ax, r, o)
hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', [0.4 0.4 0.4], 'YColor', [0.4 0.4 0.4]);
xlim(ax, [o.strip, r.Ly / 1e3 - o.strip]);
for zb = r.zones(2:4)
    xline(ax, zb / 1e3, ':', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
end
xline(ax, r.y0 / 1e3, '-', 'cape tip', 'Color', [0.6 0.6 0.6], 'LabelVerticalAlignment', 'bottom', ...
      'HandleVisibility', 'off');
xlabel(ax, 'y (km, alongshore; flow toward +y)');
end

function add_style_key_(ax, sty, txt, ink)
% line-style key (identity by pair colour is in the first panel's legend)
h = gobjects(1, numel(sty));
for s = 1:numel(sty)
    h(s) = plot(ax, NaN, NaN, sty{s}, 'Color', ink, 'LineWidth', 2, 'DisplayName', txt{s});
end
legend(ax, h, 'Location', 'best');
end

function map_pair_(a, b, o, outdir)
f = figure('Color', 'w', 'Position', [50 50 1800 800], 'Visible', 'off');
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
U = {a.Umap, b.Umap, a.Umap - b.Umap};
ttl = {[a.label ': with shoal'], [b.label ': cape only'], 'difference (shoal contribution)'};
c12 = max(prctile(abs([a.Umap(:); b.Umap(:)]), 99), eps);
c3 = max(prctile(abs(U{3}(:)), 99), eps);
lim = {c12, c12, c3};
cm = diverging_();
for k = 1:3
    ax = nexttile(tl);
    Z = U{k}; Z(~a.wet2d) = NaN;
    pcolor(ax, a.xk, a.ykm, Z'); shading(ax, 'flat');
    colormap(ax, cm); clim(ax, [-1 1] * lim{k});
    hold(ax, 'on');
    contour(ax, a.xk, a.ykm, double(a.wet2d'), [0.5 0.5], 'k', 'LineWidth', 1);
    xline(ax, a.x_line / 1e3, '--', 'Color', [0.2 0.2 0.2], 'LineWidth', 1.2);
    yline(ax, [o.strip, a.Ly / 1e3 - o.strip], ':', 'Color', [0.4 0.4 0.4]);
    if k == 3
        st = 4;
        dU = a.Umap - b.Umap; dV = a.Vmap - b.Vmap;
        dU(~a.wet2d) = NaN; dV(~a.wet2d) = NaN;
        quiver(ax, a.xk(1:st:end), a.ykm(1:st:end), dU(1:st:end, 1:st:end)', dV(1:st:end, 1:st:end)', ...
               1.5, 'Color', [0.1 0.1 0.1]);
    end
    axis(ax, 'equal', 'tight');
    xlabel(ax, 'x (km, offshore)'); ylabel(ax, 'y (km)');
    title(ax, ttl{k}, 'Interpreter', 'none');
    cb = colorbar(ax); cb.Label.String = '\int u dz (m^2 s^{-1}), + offshore';
end
title(tl, sprintf('Depth-integrated cross-shore transport, last %g days (dashed: the shelf-break line; dotted: sponge strips)', o.last), ...
      'FontWeight', 'bold');
png = fullfile(outdir, ['cape_transport_map_' a.label '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);
end

function cm = diverging_()
% blue <-> gray <-> red, equal steps per arm
blue = double([0x17 0x57 0xac]) / 255; mid = double([0xef 0xef 0xef]) / 255; red = double([0xb5 0x2a 0x2b]) / 255;
n = 128; s = linspace(0, 1, n)';
cm = [blue + (mid - blue) .* s; mid + (red - mid) .* s(2:end)];
end

function d = find_run_(name, root)
% A full path, a path under root, or a label matched against run folders at
% any depth under root (sweep_NNN_<label>, or any folder name containing it).
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));
    c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]);
c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c)
    error('cape_transport: no run folder matching "%s" under %s', name, root);
elseif numel(c) > 1
    fprintf('Several folders match "%s":\n', name);
    for k = 1:numel(c), fprintf('   %s\n', fullfile(c(k).folder, c(k).name)); end
    error('cape_transport: "%s" is ambiguous; pass cluster/run or a full path', name);
end
d = fullfile(c.folder, c.name);
end

function r = one_run_(d, o)
[~, folder] = fileparts(d);
favg = dir(fullfile(d, 'time_avg_3d_*.nc'));
fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(favg) || isempty(fmeta)
    error('cape_transport: %s needs time_avg_3d_*.nc and sweep_metadata_*.nc', d);
end
favg = fullfile(d, favg(1).name);
fm = fullfile(d, fmeta(1).name);
r.label = regexprep(folder, '^sweep_\d+_', '');

if ~ismember(strtrim(char(gatt_(fm, 'bathy', 'param'))), {'diamond', 'capeprofile'})
    warning('cape_transport: %s is not a diamond or capeprofile run; zones and the line assume a cape', r.label);
end
r.v0     = gatt_(fm, 'v0', 0.2);
r.Ly     = gatt_(fm, 'Ly', NaN);
r.y0     = gatt_(fm, 'shoal_y0', r.Ly / 2);
cape     = gatt_(fm, 'cape_length', 0);
sigma    = gatt_(fm, 'sigma', 4600);
Zs       = gatt_(fm, 'Zs', -5);
h_deep   = gatt_(fm, 'h_deep', -50);
r.has_shoal = Zs > h_deep;
r.x_line = gatt_(fm, 'jet_xs', 47e3);
if ~isempty(o.x_line), r.x_line = o.x_line * 1e3; end
r.z_split = gatt_(fm, 'Zsh', -24);
if ~isempty(o.z_split), r.z_split = o.z_split; end
if gatt_(fm, 'open_y', 0) == 1 && gatt_(fm, 'outflow_sponge', 0) ~= 1
    warning('cape_transport: %s has no outflow velocity sponge; check the NE corner before trusting the lee zone', r.label);
end

% zones along y: the cape's half-base (cape_length / tan(cape_angle); diamond's
% coasts are at 45 degrees, capeprofile's at cape_angle to the y axis), or 2 sigma with no cape
b = cape / tand(gatt_(fm, 'cape_angle', 45)); if b <= 0, b = 2 * sigma; end
s = o.strip * 1e3;
r.zones = [s, r.y0 - b, r.y0, r.y0 + b, r.Ly - s];

x = double(rd_(favg, {'x_caa', 'xC', 'xc'}));
y = double(rd_(favg, {'y_aca', 'yC', 'yc'}));
z = double(rd_(favg, {'z_aac', 'zC', 'zc'}));
dz = double(rd_(favg, {'Δz_aac'}, []));
if isempty(dz), dz = gradient(z); end
dz = dz(:)';
dx = x(2) - x(1); dy = y(2) - y(1);
nx = numel(x); ny = numel(y); nz = numel(z);
if isnan(r.Ly), r.Ly = max(y) + dy / 2; r.y0 = r.Ly / 2; end
ta = double(ncread(favg, 'time'));
td = ta / 86400;
use = find(ta > 0 & td >= td(end) - o.last + 1e-6);   % 10-day means ending in the last o.last days
if isempty(use), use = numel(ta); end
m = numel(use);
r.days = [td(use(1)) - 10, td(use(end))];

[~, ix] = min(abs(x - r.x_line));
r.x_line = x(ix);
nm = @(c) pick_(favg, c);
un = nm({'u_c', 'u'}); vn = nm({'v_c', 'v'});
line_ = @(v) reshape(double(ncread(favg, v, [ix 1 1 1], [1 ny nz numel(ta)])), ny, nz, []);
u  = line_(un);  v  = line_(vn);  T = line_(nm({'T'}));
uu = line_(nm({'uu'})); vv = line_(nm({'vv'})); ww = line_(nm({'ww'})); w = line_(nm({'w_c', 'w'}));
uT = line_(nm({'uT'}));
u = u(:,:,use); v = v(:,:,use); w = w(:,:,use); T = T(:,:,use);
uu = uu(:,:,use); vv = vv(:,:,use); ww = ww(:,:,use); uT = uT(:,:,use);
% wet cells on the line: immersed cells hold exactly zero velocity variance
wet = any(uu > 0 | vv > 0, 3);                                          % ny x nz
H = sum(wet .* dz, 2);

um = mean(u, 3);
r.q = sum(um .* wet .* dz, 2);                                          % m^2/s, per metre of coast
up = z(:)' >= r.z_split;
r.q_upper = sum(um .* wet .* up .* dz, 2);
% eddy terms over the whole window: <ab> - <a><b>, the averages over the m records
eke = 0.5 * ((mean(uu, 3) - um.^2) + (mean(vv, 3) - mean(v, 3).^2) + (mean(ww, 3) - mean(w, 3).^2));
r.eke = sum(max(eke, 0) .* wet .* dz, 2) ./ max(H, eps);  r.eke(H == 0) = NaN;
r.ft = sum((mean(uT, 3) - um .* mean(T, 3)) .* wet .* dz, 2);           % C m^2/s

r.yk = y(:) / 1e3;
in = y(:) >= r.zones(1) & y(:) <= r.zones(5);
r.Q_net = sum(r.q(in)) * dy;
r.Q_out = sum(max(r.q(in), 0)) * dy;
r.Q_upper = sum(r.q_upper(in)) * dy;
r.Qz = zeros(1, 4);
for k = 1:4
    zk = y(:) >= r.zones(k) & y(:) < r.zones(k + 1);
    r.Qz(k) = sum(r.q(zk)) * dy;
end
r.cum = cumsum(r.q .* in) * dy;  r.cum(~in) = NaN;
r.EKE = sum(r.eke(in & H > 0) .* H(in & H > 0)) / max(sum(H(in & H > 0)), eps);
r.FT = sum(r.ft(in)) * dy;

% ── alongshore shelf transport through y = y_up, inshore of the line ──────
[~, jup] = min(abs(y - o.y_up * 1e3));
vrow = reshape(double(ncread(favg, vn, [1 jup 1 1], [nx 1 nz numel(ta)])), nx, nz, []);
uurow = reshape(double(ncread(favg, nm({'uu'}), [1 jup 1 1], [nx 1 nz numel(ta)])), nx, nz, []);
wetr = any(uurow(:,:,use) > 0, 3);
sh = x(:) < r.x_line;
r.Q_shelf = sum(sum(mean(vrow(sh,:,use), 3) .* wetr(sh,:) .* dz)) * dx;
r.gs = [gatt_(fm, 'gs_v', 0), gatt_(fm, 'gs_x', 65e3), gatt_(fm, 'gs_w', 8e3)];
vinf = v_inf_(x(:), r.v0, gatt_(fm, 'jet_xs', 47e3), r.gs);
r.Q_tgt = sum(sum(vinf(sh) .* wetr(sh,:) .* dz)) * dx;

% ── the jet's position: time-mean v across the domain at four sections ───
% upstream (y_up), the cape tip, the end of the cape's lee flank, and the
% middle of the lee; against the imposed v∞(x). Only for jet runs.
r.vinf = vinf; r.xk = x(:) / 1e3; r.zk = z(:);
r.Lx = gatt_(fm, 'Lx', max(x) + dx / 2); r.Le = gatt_(fm, 'east_sponge_width', 0);
r.sec = struct('y', {}, 'vdm', {}, 'V', {}, 'T', {}, 'wet', {}, 'pk', {}, 'xc', {}, 'xe', {}, 'vb', {});
if r.gs(1) > 0
    [r.pk0, r.xc0, r.xe0, r.vb0] = jet_core_(x(:), vinf, r.x_line);
    ysec = [o.y_up * 1e3, r.y0, r.y0 + b, (r.y0 + b + r.Ly - s) / 2];
    tn = nm({'T'});
    for k = 1:numel(ysec)
        [~, j] = min(abs(y - ysec(k)));
        rd = @(v) mean(reshape(double(ncread(favg, v, [1 j 1 use(1)], [nx 1 nz m])), nx, nz, []), 3);
        V = rd(vn); TT = rd(tn); UU = rd(nm({'uu'}));
        wk = UU > 0;
        Hk = sum(wk .* dz, 2);
        vdm = sum(V .* wk .* dz, 2) ./ max(Hk, eps); vdm(Hk == 0) = NaN;
        [pk, xc, xe, vb] = jet_core_(x(:), vdm, r.x_line);
        V(~wk) = NaN; TT(~wk) = NaN;
        r.sec(k) = struct('y', y(j), 'vdm', vdm, 'V', V, 'T', TT, 'wet', wk, 'pk', pk, 'xc', xc, 'xe', xe, 'vb', vb);
    end
end

% ── maps of depth-integrated transport, mean over the window ─────────────
r.Umap = zeros(nx, ny); r.Vmap = zeros(nx, ny); anyw = false(nx, ny);
for n = use(:)'
    u3 = double(ncread(favg, un, [1 1 1 n], [nx ny nz 1]));
    v3 = double(ncread(favg, vn, [1 1 1 n], [nx ny nz 1]));
    r.Umap = r.Umap + sum(u3 .* reshape(dz, 1, 1, []), 3) / m;
    r.Vmap = r.Vmap + sum(v3 .* reshape(dz, 1, 1, []), 3) / m;
    anyw = anyw | any(u3 ~= 0 | v3 ~= 0, 3);
end
r.wet2d = anyw;
r.xk = x(:) / 1e3; r.ykm = y(:) / 1e3;
end

function v = v_inf_(x, v0, xs, gs)
% The model's inflow profile v∞(x) (flow_over_shoals_sweep.jl, sigmoid_v_bc),
% as in inflow_diagnostics.m: coastal sigmoid at 3 km, offshore sigmoid at
% xs = jet_xs, k pinned to 150 km; plus the Gulf Stream-like jet
% gs = [gs_v gs_x gs_w], v_gs = gs_v sech^2((x - gs_x) / gs_w) (0 if absent).
k1 = 80 / 150e3; k2 = 40 / 150e3;
s1 = 1 ./ (1 + exp(-k1 * (x - 3e3)));
s2 = 1 ./ (1 + exp(k2 * (x - xs)));
v = v0 * min(max((s1 - 1) + s2, 0), 1);
if nargin > 3 && gs(1) ~= 0
    v = v + gs(1) ./ cosh((x - gs(2)) / gs(3)).^2;
end
end

function [pk, xc, xe, vb] = jet_core_(x, v, x_line)
% the jet offshore of the shelf break: peak, core x, the inshore edge at half
% the peak (walking inshore from the core while v >= pk/2, stopping at the
% shelf break: = x_line when half-peak speeds reach onto the shelf), and v at
% the shelf break
off = find(x > x_line);
[pk, i] = max(v(off)); i = off(i);
xc = x(i);
j = i;
while j > off(1) && v(j - 1) >= pk / 2, j = j - 1; end
xe = x(j);
vb = interp1(x, v, x_line);
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name);
    if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function n = pick_(f, names)
info = ncinfo(f);
have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('cape_transport: none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try
        d = ncread(f, names{k}); return;
    catch
    end
end
if nargin > 2, d = default; return; end
error('cape_transport: none of {%s} in %s', strjoin(names, ', '), f);
end
