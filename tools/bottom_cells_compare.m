function T = bottom_cells_compare(root, varargin)
% T = bottom_cells_compare(root, ...)
%
% Reads the channel tests of src/test_bottom_cells.jl and answers its three
% questions:
%   1  STAIRCASE   GridFittedBottom (gfb) vs PartialCellBottom (pcb): the
%                  shoal's form drag, grid-scale w on its flanks and near-bed
%                  stratification, against Δz. The better bottom changes less.
%   2  DRAG LAW    log law per cell vs fixed C_d (_fix): does the skin stress
%                  of the flat shelf converge as Δz shrinks?
%   3  SCALING     pcb_1.0 at s = 0.5, 1, 2: identical dimensionless results
%                  if the model is self-similar.
%
% Per run, over the last 3 days (fields.nc, 6-hourly; ts.nc, hourly):
%   V/V0       domain-mean v over the inflow speed
%   dV/V0      V minus its flat twin (same Δz, drag law, scale), over V0. Not
%              a drag measure: on the f-plane the shoal's form drag turns the
%              current (a mean U appears) as much as it slows it; use form
%   R, skin, form   the momentum budget per unit area, kinematic, over V0^2.
%              R = H (Fv - f U - dV/dt), the drag the forcing balances;
%              skin = <C_d |u_b| v_b>, the bottom stress from each column's
%              own bottom cell and C_d (bottom.nc); form = R - skin, the
%              pressure (form) drag on the shoal plus anything spurious
%   w_rms      rms vertical velocity at the top of the bottom cell over the
%              shoal's flanks (where |grad z_b| > 30% of its maximum), over
%              V0 times the flank slope
%   w_noise    the grid-scale share of that w: rms(w - its 3x3 mean) / rms(w).
%              A staircase puts w spikes at each riser; a smooth bottom does not
%   N2_flank   column stratification over the flanks, over the initial N^2
%              (lost stratification = near-bed mixing)
%   EKE_lee    surface 0.5 <u'^2 + v'^2> in the lee box (last 5 days of
%              top.nc), over V0^2
%
% root: the bottom_cells output folder (default: derecho scratch, else
% ../sweep_output/bottom_cells). Options: 'name' (figure name).
% Prints a table and the three answers; writes plots/bottom_cells_<name>.png
% and plots/bottom_cells_w_<name>.png (near-bottom w maps).

ip = inputParser;
addParameter(ip, 'name', 'channel');
parse(ip, varargin{:});
o = ip.Results;
here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(root)
    root = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output/bottom_cells';
    if ~isfolder(root), root = fullfile(here, '..', 'sweep_output', 'bottom_cells'); end
end
d = dir(root); d = d([d.isdir] & ~startsWith({d.name}, '.'));
d = d(arrayfun(@(e) isfile(fullfile(root, e.name, 'ts.nc')), d));
if isempty(d), error('bottom_cells_compare: no runs with ts.nc under %s', root); end

R = cell(numel(d), 1);
for k = 1:numel(d)
    R{k} = one_(fullfile(root, d(k).name));
end
% flat twins
for k = 1:numel(R)
    R{k}.dV = NaN;
    if strcmp(R{k}.kind, 'flat'), continue; end
    for j = 1:numel(R)
        if strcmp(R{j}.kind, 'flat') && abs(R{j}.dz - R{k}.dz) < 1e-9 && R{j}.fixed == R{k}.fixed && R{j}.s == R{k}.s
            R{k}.dV = (R{k}.V - R{j}.V) / R{k}.V0;
        end
    end
end
% stability variants (_dt, _mf, _cfl, _nolim tokens): reported on their own,
% kept out of the staircase / drag-law / scaling comparisons
isv = cellfun(@(r) r.variant, R);
Rv = R(isv); R = R(~isv);
isff = cellfun(@(r) any(strcmp(strsplit(r.tags, '_'), 'ff')), Rv);
Rf = Rv(isff); Rv = Rv(~isff);
key = cellfun(@(r) sprintf('%d%s%08.3f%d%06.2f', r.s ~= 1, r.kind, 10 - r.dz, r.fixed, r.s), R, 'UniformOutput', false);
[~, ord] = sort(key); R = R(ord);

% ── table ────────────────────────────────────────────────────────────────
col = @(f) cellfun(f, R);
T = table(col(@(r) r.dz), col(@(r) r.fixed), col(@(r) r.s), col(@(r) r.V / r.V0), col(@(r) r.dV), ...
          col(@(r) r.R), col(@(r) r.skin), col(@(r) r.form), col(@(r) r.w_rms), col(@(r) r.w_noise), ...
          col(@(r) r.N2f), col(@(r) r.eke), col(@(r) r.drift), col(@(r) r.ceff), ...
          'RowNames', cellfun(@(r) r.name, R, 'UniformOutput', false), ...
          'VariableNames', {'dz', 'fixed', 'scale', 'V_V0', 'dV_V0', 'R', 'skin', 'form', 'w_rms', 'w_noise', ...
                            'N2_flank', 'EKE_lee', 'drift', 'Cd_eff'});
fprintf('\nChannel tests (src/test_bottom_cells.jl), last 3 days. R, skin, form per unit area over V0^2.\n\n');
fprintf('%-14s %6s %4s %4s | %6s %7s | %8s %8s %8s | %6s %7s | %7s %8s | %7s\n', 'case', 'dz', 'drag', 's', ...
        'V/V0', 'dV/V0', 'R', 'skin', 'form', 'w_rms', 'w_noise', 'N2 flk', 'EKE lee', 'drift');
fprintf('%s\n', repmat('-', 1, 122));
for k = 1:numel(R)
    r = R{k};
    fprintf('%-14s %6.3f %4s %4g | %6.3f %7.4f | %8.2e %8.2e %8.2e | %6.2f %7.3f | %7.3f %8.2e | %6.1f%%\n', ...
            r.name, r.dz, ternary_(r.fixed, 'fix', 'log'), r.s, r.V / r.V0, r.dV, r.R, r.skin, r.form, ...
            r.w_rms, r.w_noise, r.N2f, r.eke, 100 * r.drift);
end
fprintf(['dz: at s = 1 (the run''s own Δz is dz * s). drift: change of V over the last 3 days, %% of V;\n' ...
         'large drift means the budget is not steady and form = R - skin carries dV/dt.\n']);

% ── the three answers ────────────────────────────────────────────────────
pick = @(kind, fx, s) R(cellfun(@(r) strcmp(r.kind, kind) && r.fixed == fx && r.s == s, R));
fprintf('\n1  STAIRCASE (log-law drag): the shoal''s form drag and flank w against dz\n');
fprintf('   %-6s | %9s %9s | %8s %8s | %8s %8s\n', 'dz', 'form gfb', 'form pcb', 'noise gf', 'noise pc', 'N2 gfb', 'N2 pcb');
gf = pick('gfb', false, 1); pc = pick('pcb', false, 1);
dzs = sort(unique(cellfun(@(r) r.dz, R(cellfun(@(r) r.s == 1, R)))), 'descend');
for q = dzs'
    a = gf(cellfun(@(r) abs(r.dz - q) < 1e-9, gf)); b = pc(cellfun(@(r) abs(r.dz - q) < 1e-9, pc));
    fprintf('   %-6.3f | %9.2e %9.2e | %8.3f %8.3f | %8.3f %8.3f\n', q, val_(a, 'form'), val_(b, 'form'), ...
            val_(a, 'w_noise'), val_(b, 'w_noise'), val_(a, 'N2f'), val_(b, 'N2f'));
end
fprintf('   The better bottom: form drag and w_noise change less from dz = 1 to 0.25.\n');
fprintf('\n2  DRAG LAW: flat-shelf skin stress against dz (converged = flat across rows)\n');
fprintf('   %-6s | %9s %9s | %9s %9s\n', 'dz', 'flat log', 'flat fix', 'pcb log', 'pcb fix');
fl = pick('flat', false, 1); ff = pick('flat', true, 1); pf = pick('pcb', true, 1);
for q = dzs'
    m = @(c) c(cellfun(@(r) abs(r.dz - q) < 1e-9, c));
    fprintf('   %-6.3f | %9.2e %9.2e | %9.2e %9.2e\n', q, val_(m(fl), 'skin'), val_(m(ff), 'skin'), ...
            val_(m(pc), 'skin'), val_(m(pf), 'skin'));
end
fprintf(['   Caution: log-law runs are forced in proportion to their nominal C_d, so stresses across dz are\n' ...
         '   not like for like; compare the effective drag coefficient below instead.\n']);
fprintf('   Effective C_d = <|tau_b|> / <|depth-mean u|^2> (independent of the forcing): constant across dz = converged\n');
fprintf('   %-6s | %9s %9s | %9s %9s | %9s\n', 'dz', 'flat log', 'flat fix', 'pcb log', 'pcb fix', 'gfb log');
gl = pick('gfb', false, 1);
for q = dzs'
    m = @(c) c(cellfun(@(r) abs(r.dz - q) < 1e-9, c));
    fprintf('   %-6.3f | %9.2e %9.2e | %9.2e %9.2e | %9.2e\n', q, val_(m(fl), 'ceff'), val_(m(ff), 'ceff'), ...
            val_(m(pc), 'ceff'), val_(m(pf), 'ceff'), val_(m(gl), 'ceff'));
end
fprintf('\n3  SCALING (pcb, dz = 1 at s = 1; lengths and V0 times s, same cells)\n');
fprintf('   %-5s | %7s %9s %9s %9s\n', 's', 'V/V0', 'form', 'EKE lee', 'N2 flank');
sc = R(cellfun(@(r) strcmp(r.kind, 'pcb') && ~r.fixed && abs(r.dz - 1) < 1e-9, R));
[~, so] = sort(cellfun(@(r) r.s, sc)); sc = sc(so);
for k = 1:numel(sc)
    r = sc{k};
    fprintf('   %-5g | %7.3f %9.2e %9.2e %9.3f\n', r.s, r.V / r.V0, r.form, r.eke, r.N2f);
end
fprintf('   Self-similar: the rows match.\n');
if ~isempty(Rf)
    fprintf(['\nVERTICAL RESOLUTION (_ff: forcing fixed; partial cells, log law per cell, as the roughness sweep)\n' ...
             '   EKE lee - flat: the shoal''s wake above the flat twin''s inertial oscillations\n']);
    fprintf('   %-6s | %9s %9s | %11s | %8s %8s\n', 'dz', 'form', 'C_d eff', 'EKE - flat', 'w_noise', 'N2 flk');
    sh = Rf(cellfun(@(r) ~strcmp(r.kind, 'flat'), Rf)); fl2 = Rf(cellfun(@(r) strcmp(r.kind, 'flat'), Rf));
    [~, o2] = sort(cellfun(@(r) r.dz, sh), 'descend'); sh = sh(o2);
    for k = 1:numel(sh)
        r = sh{k};
        q = fl2(cellfun(@(x) abs(x.dz - r.dz) < 1e-9, fl2));
        e0 = NaN; if ~isempty(q), e0 = q{1}.eke; end
        fprintf('   %-6.3f | %9.2e %9.2e | %11.2e | %8.3f %8.3f\n', r.dz, r.form, r.ceff, r.eke - e0, r.w_noise, r.N2f);
    end
    fprintf('   Converged: the rows stop changing as dz halves.\n');
end
if ~isempty(Rv)
    fprintf('\nSTABILITY VARIANTS (same physics, different Δt control): should match their base case\n');
    fprintf('   %-18s %-6s %6s %6s | %7s %9s %9s %8s\n', 'case', 'base', 'max dt', 'min fr', 'V/V0', 'form', 'skin', 'w_noise');
    for k = 1:numel(Rv)
        r = Rv{k};
        b = R(cellfun(@(q) strcmp(q.kind, r.kind) && abs(q.dz - r.dz) < 1e-9 && q.fixed == r.fixed && q.s == r.s, R));
        fprintf('   %-18s %-6s %6.0f %6.2f | %7.4f %9.2e %9.2e %8.3f\n', r.name, 'var', r.maxdt, r.mf, r.V / r.V0, r.form, r.skin, r.w_noise);
        if ~isempty(b)
            q = b{1};
            fprintf('   %-18s %-6s %6.0f %6.2f | %7.4f %9.2e %9.2e %8.3f\n', q.name, 'base', q.maxdt, q.mf, q.V / q.V0, q.form, q.skin, q.w_noise);
        end
    end
end
fprintf('\n');

% ── figure 1: the answers ────────────────────────────────────────────────
outdir = fullfile(here, '..', 'plots');
if ~isfolder(outdir), mkdir(outdir); end
pal = struct('gfb', [0.89 0.29 0.20], 'pcb', [0.15 0.49 0.88], 'flat', [0.35 0.35 0.35]);
ink2 = [0.4 0.4 0.4];
f = figure('Color', 'w', 'Position', [50 50 1800 1000], 'Visible', 'off');
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); prep_(ax);
ls = {'-', '--', ':'}; dzl = [1 0.5 0.25];
for k = 1:numel(R)
    r = R{k};
    if r.s ~= 1, continue; end
    st = ls{min(3, find(abs(dzl - r.dz) < 1e-9, 1))}; if isempty(st), st = '-'; end
    lw = 1.5 + r.fixed;
    plot(ax, r.t / 86400, r.Vt / r.V0, st, 'Color', pal.(r.kind), 'LineWidth', lw, 'DisplayName', r.name, ...
         'Tag', ternary_(r.fixed, 'fix', 'log'));
end
xlabel(ax, 'time (days)'); ylabel(ax, 'V / V_0');
title(ax, '(a) domain-mean current (solid 1 m, dashed 0.5, dotted 0.25; thick: fixed C_d)');
legend(ax, 'Location', 'best', 'Interpreter', 'none', 'NumColumns', 2, 'FontSize', 7);

ax = nexttile(tl); prep_(ax);
series_(ax, pick('gfb', false, 1), 'form', pal.gfb, 'o-', 'gfb, log law');
series_(ax, pick('pcb', false, 1), 'form', pal.pcb, 'o-', 'pcb, log law');
series_(ax, pick('pcb', true, 1), 'form', pal.pcb, 's--', 'pcb, fixed C_d');
xlabel(ax, '\Deltaz (m)'); ylabel(ax, 'form drag / V_0^2');
title(ax, '(b) the shoal''s form drag (should converge)'); legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
series_(ax, pick('flat', false, 1), 'ceff', pal.flat, 'o-', 'flat, log law');
series_(ax, pick('flat', true, 1), 'ceff', pal.flat, 's--', 'flat, fixed C_d');
series_(ax, pick('pcb', false, 1), 'ceff', pal.pcb, 'o-', 'pcb, log law');
series_(ax, pick('pcb', true, 1), 'ceff', pal.pcb, 's--', 'pcb, fixed C_d');
series_(ax, pick('gfb', false, 1), 'ceff', pal.gfb, 'o-', 'gfb, log law');
xlabel(ax, '\Deltaz (m)'); ylabel(ax, '<|\tau_b|> / <|depth-mean u|^2>');
title(ax, '(c) effective drag coefficient: does the drag law converge?'); legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
series_(ax, pick('gfb', false, 1), 'w_noise', pal.gfb, 'o-', 'gfb');
series_(ax, pick('pcb', false, 1), 'w_noise', pal.pcb, 'o-', 'pcb');
xlabel(ax, '\Deltaz (m)'); ylabel(ax, 'grid-scale share of near-bed w');
title(ax, '(d) staircase signature on the flanks'); legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
series_(ax, pick('gfb', false, 1), 'N2f', pal.gfb, 'o-', 'gfb');
series_(ax, pick('pcb', false, 1), 'N2f', pal.pcb, 'o-', 'pcb');
series_(ax, pick('flat', false, 1), 'N2f', pal.flat, 'o-', 'flat');
xlabel(ax, '\Deltaz (m)'); ylabel(ax, 'N^2 / N^2_{initial}');
title(ax, '(e) stratification left over the flanks'); legend(ax, 'Location', 'best');

ax = nexttile(tl); prep_(ax);
if ~isempty(sc)
    s = cellfun(@(r) r.s, sc);
    M = [cellfun(@(r) r.V / r.V0, sc), cellfun(@(r) r.form, sc) / max(eps, sc{1}.form), ...
         cellfun(@(r) r.eke, sc) / max(eps, sc{1}.eke), cellfun(@(r) r.N2f, sc)];
    bar(ax, M');                                          % groups: the metrics; bars: s
    set(ax, 'XTick', 1:4, 'XTickLabel', {'V/V_0', 'form (rel.)', 'EKE lee (rel.)', 'N^2 flank'});
    legend(ax, compose('s = %g', s), 'Location', 'best');
    ylabel(ax, 'value (rel.: over the smallest s)');
end
title(ax, '(f) self-similarity: lengths and V_0 \times s');
title(tl, 'Bottom representation and drag: channel tests', 'FontWeight', 'bold');
png = fullfile(outdir, ['bottom_cells_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 130);
fprintf('Wrote %s\n', png);
close(f);

% ── figure 2: near-bottom w over the shoal, gfb vs pcb ───────────────────
sh = R(cellfun(@(r) ~strcmp(r.kind, 'flat') && ~r.fixed && r.s == 1, R));
if ~isempty(sh)
    kinds = {'gfb', 'pcb'};
    dzs2 = sort(unique(cellfun(@(r) r.dz, sh)), 'descend');
    f = figure('Color', 'w', 'Position', [50 50 380 * numel(dzs2) + 120 760], 'Visible', 'off');
    tl = tiledlayout(f, 2, numel(dzs2), 'TileSpacing', 'compact', 'Padding', 'compact');
    wl = max(cellfun(@(r) prctile(abs(r.wmap(:)), 99), sh));
    for a = 1:2
        for q = 1:numel(dzs2)
            ax = nexttile(tl);
            m = sh(cellfun(@(r) strcmp(r.kind, kinds{a}) && abs(r.dz - dzs2(q)) < 1e-9, sh));
            if isempty(m), axis(ax, 'off'); continue; end
            r = m{1};
            pcolor(ax, r.xk, r.yk, r.wmap' * 86400); shading(ax, 'flat'); hold(ax, 'on');
            contour(ax, r.xk, r.yk, -r.zb', 6:3:21, 'k', 'LineWidth', 0.4);
            colormap(ax, diverging_()); clim(ax, [-1 1] * wl * 86400);
            axis(ax, 'equal', 'tight'); ylim(ax, [max(0, r.ys - 15), r.ys + 15] );
            title(ax, sprintf('%s, \\Deltaz = %g m: w noise %.2f', kinds{a}, r.dz, r.w_noise));
            xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)');
        end
    end
    cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'w at the top of the bottom cell (m/day), last snapshot';
    title(tl, {'Near-bottom w over the shoal (isobaths every 3 m)', 'a staircase shows as stripes along the isobaths'}, 'FontWeight', 'bold');
    png = fullfile(outdir, ['bottom_cells_w_' o.name '.png']);
    exportgraphics(f, png, 'Resolution', 130);
    fprintf('Wrote %s\n', png);
    close(f);
end
end

% ═════════════════════════════════════════════════════════════════════════

function r = one_(d)
[~, nm_, ex_] = fileparts(d); r.name = [nm_ ex_];
tok = strsplit(r.name, '_'); extra = tok(3:end);
extra(strcmp(extra, 'fix')) = []; extra(~cellfun(@isempty, regexp(extra, '^s[\d.]+$', 'once'))) = [];
r.variant = ~isempty(extra); r.tags = strjoin(extra, '_');
ft = fullfile(d, 'ts.nc'); ff = fullfile(d, 'fields.nc'); fb = fullfile(d, 'bottom.nc'); fs = fullfile(d, 'top.nc');
a = @(n) double(ncreadatt(ft, '/', n));
r.kind = ncreadatt(ft, '/', 'kind'); r.fixed = a('fixed') ~= 0; r.s = a('scale');
r.dz = a('dz') / r.s; r.V0 = a('V0'); f0 = a('f0'); N2 = a('N2'); Fv = a('Fv');
r.mf = a('min_frac'); r.maxdt = NaN; try, r.maxdt = a('max_dt'); catch, end
r.ys = a('y_s') / 1e3; ys = a('y_s'); sig = a('sigma'); xs = a('x_s'); Ls = a('L_s');
try, r.t = double(ncread(ft, 'time')); catch, r.t = double(ncread(ft, 't')); end; r.Vt = double(ncread(ft, 'V')); Ut = double(ncread(ft, 'U'));
last = r.t >= r.t(end) - 3 * 86400;
r.V = mean(r.Vt(last)); U = mean(Ut(last));
pf = polyfit(r.t(last), r.Vt(last), 1); dVdt = pf(1);
r.drift = dVdt * 3 * 86400 / r.V;

kb = double(ncread(fb, 'kb')); hb = double(ncread(fb, 'hb')); Cd = double(ncread(fb, 'Cd')); r.zb = double(ncread(fb, 'zb'));
x = double(ncread(fb, 'x')); y = double(ncread(fb, 'y'));
r.xk = x / 1e3; r.yk = y / 1e3;
zf = double(ncread(ff, 'z_aaf')); zc = double(ncread(ff, 'z_aac'));
[nx, ny] = size(kb); nz = numel(zc);
wet = kb > 0;
bot = nan(nx, ny); bot(wet) = zf(kb(wet) + 1) - hb(wet);     % the model's bottom
Hcol = -bot; Hbar = mean(Hcol(wet));
% flank columns: |grad z_b| above 30% of its maximum
[gy, gx] = gradient(r.zb, y(2) - y(1), x(2) - x(1));
sl = hypot(gx, gy);
flank = sl > 0.3 * max(sl(:)) & wet;
slope = sqrt(mean(sl(flank) .^ 2));
if ~any(flank(:)), slope = NaN; end
nt = numel(ncread(ff, 'time'));
[I, J] = ndgrid(1:nx, 1:ny);
iw = find(wet);
skin = zeros(nt, 1); ceff = zeros(nt, 1); wr = []; wn = []; n2 = [];
% thickness of each wet cell (the bottom cell's own height hb), for depth means
dzc = diff(zf(:)); K = reshape(1:nz, 1, 1, []);
Wt = (K > kb) .* reshape(dzc, 1, 1, []) + (K == kb) .* hb; Wt(~repmat(wet, 1, 1, nz)) = 0;
for q = 1:nt
    u = double(ncread(ff, 'u', [1 1 1 q], [Inf Inf Inf 1]));
    v = double(ncread(ff, 'v', [1 1 1 q], [Inf Inf Inf 1]));
    w = double(ncread(ff, 'w', [1 1 1 q], [Inf Inf Inf 1]));
    b = double(ncread(ff, 'b', [1 1 1 q], [Inf Inf Inf 1]));
    uc = 0.5 * (u + circshift(u, -1, 1)); vc = 0.5 * (v + circshift(v, -1, 2));    % periodic: to centres
    ib = sub2ind([nx ny nz], I(iw), J(iw), kb(iw));
    ub = uc(ib); vb = vc(ib);
    skin(q) = mean(Cd(iw) .* hypot(ub, vb) .* vb);
    % effective drag coefficient: bottom-stress magnitude over the depth-mean speed squared
    ubar = sum(Wt .* uc, 3) ./ sum(Wt, 3); vbar = sum(Wt .* vc, 3) ./ sum(Wt, 3);
    ceff(q) = mean(Cd(iw) .* (ub .^ 2 + vb .^ 2)) / mean(ubar(iw) .^ 2 + vbar(iw) .^ 2);
    wb = nan(nx, ny); wb(iw) = w(sub2ind([nx ny nz + 1], I(iw), J(iw), kb(iw) + 1));
    if any(flank(:))
        wsm = conv2(padarray_(wb), ones(3) / 9, 'valid');
        wr(end + 1) = sqrt(mean(wb(flank) .^ 2));                       %#ok<AGROW>
        wn(end + 1) = sqrt(mean((wb(flank) - wsm(flank)) .^ 2)) / wr(end);  %#ok<AGROW>
        bt = b(:, :, nz); bb = nan(nx, ny); bb(iw) = b(ib);
        zbc = bot + hb / 2;
        n2c = (bt - bb) ./ (zc(nz) - zbc);
        n2(end + 1) = median(n2c(flank), 'omitnan') / N2;              %#ok<AGROW>
    end
    if q == nt, r.wmap = wb; end
end
r.skin = mean(skin) / r.V0^2;
r.ceff = mean(ceff);
r.R = Hbar * (Fv - f0 * U - dVdt) / r.V0^2;
r.form = r.R - r.skin;
r.w_rms = mean(wr) / (r.V0 * slope); r.w_noise = mean(wn); r.N2f = mean(n2);
if isempty(wr), r.w_rms = NaN; r.w_noise = NaN; r.N2f = NaN; end
% lee EKE at the surface, last 5 days
tt = double(ncread(fs, 'time')); kt = find(tt >= tt(end) - 5 * 86400);
xb = find(x >= xs - Ls & x <= xs + Ls); yb = find(y >= ys + 2 * sig & y <= ys + 2 * sig + 3 * sig);
us = squeeze(double(ncread(fs, 'u', [xb(1) yb(1) 1 kt(1)], [numel(xb) numel(yb) 1 numel(kt)])));
vs = squeeze(double(ncread(fs, 'v', [xb(1) yb(1) 1 kt(1)], [numel(xb) numel(yb) 1 numel(kt)])));
r.eke = mean(0.5 * (var(us, 0, 3) + var(vs, 0, 3)), 'all') / r.V0^2;
end

function A = padarray_(A)
% periodic pad by one cell (no toolbox needed)
A = [A(end, :); A; A(1, :)]; A = [A(:, end), A, A(:, 1)];
end

function v = val_(c, f)
if isempty(c), v = NaN; else, v = c{1}.(f); end
end

function series_(ax, c, f, colr, st, nm)
if isempty(c), return; end
dz = cellfun(@(r) r.dz, c); y = cellfun(@(r) r.(f), c);
[dz, o] = sort(dz); y = y(o);
plot(ax, dz, y, st, 'Color', colr, 'LineWidth', 2, 'MarkerFaceColor', colr, 'DisplayName', nm);
set(ax, 'XScale', 'log', 'XDir', 'reverse');
end

function prep_(ax)
hold(ax, 'on'); grid(ax, 'on'); box(ax, 'off');
set(ax, 'GridColor', [0.906 0.906 0.906], 'GridAlpha', 1, 'XColor', [0.4 0.4 0.4], 'YColor', [0.4 0.4 0.4]);
end

function cm = diverging_()
blue = double([0x17 0x57 0xac]) / 255; mid = double([0xef 0xef 0xef]) / 255; red = double([0xb5 0x2a 0x2b]) / 255;
n = 128; s = linspace(0, 1, n)';
cm = [blue + (mid - blue) .* s; mid + (red - mid) .* s(2:end)];
end

function s = ternary_(c, a, b)
if c, s = a; else, s = b; end
end
