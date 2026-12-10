function T = steering_test(runs, varargin)
% T = steering_test(runs, ...)
%
% Test of the GEOMETRIC steering theory (vault: "Shoal steering and exchange
% -- theory section draft (2026-12-09)", section 3.2, prediction 1) on the
% time-mean flow of finished runs.
%
% THEORY. Under PV conservation a column crosses the cape-shoal only where
% the ridge is a small enough fraction of the water depth,
%     1 - h_ridge(x) / H(x) <= eps,        eps = gamma Ro_h            (4)
% so the ridge is a WALL out to the crossing point x_x, the first x
% (moving offshore) where (4) holds. All upstream shelf water inshore of x_x
% is turned offshore along the upstream flank, so for a gate x = X on that
% flank
%     Q_off(X) = Q_up(X) = int_0^X int v dz dx (upstream),  X <= x_x    (8)
% and past x_x the gate sees only the overshoot. The steered transport is
%     Q_s = Q_up(x_x).                                                  (7)
% eps is one number for every geometry here (v0, f and sigma are the same in
% all runs, so gamma and Ro_h cannot be separated): fit it once.
%
% MEASURED, per run, from the window mean of time_avg_3d_*.nc:
%   Q_off(X)   offshore transport (mSv, > 0 offshore) through x = X, all
%              depths, over the upstream flank y0 - b .. y0 (cape S zone of
%              cape_transport, b the cape's half-base)
%   Q_bot(X)   the part in the lower half of each column (z < -h(x,y)/2):
%              steering should be bottom-weighted (section 3.3); its own
%              peak x_x,bot against the full-depth x_x, and against
%              Q_up,bot(X), the lower half of the upstream inflow
%   Q_up(X)    mean v integrated over depth and x = 0..X at the upstream row
%              y_up (default 1 km past the south strip, straight coast)
%   x_x, Q_s   where Q_off peaks and its value: the measured crossing point
%              and steered transport
%   h_ridge(x) shallowest depth over y0 - b .. y0 + b (0 on land), H(x) the
%              depth at y_up, both from the wet mask (partial cells ignored)
%   Q_io(X)    inflow minus outflow transport inshore of X, at the rows 1 km
%              inside the south and north strips: in a steady state the net
%              offshore transport through X along the whole coast. Eq. 9 is
%              Q_io ~ 0 for all X only if the jet leaves with the profile it
%              came in with; the summary is the offshore shift of the jet's
%              transport centroid (x < 90 km), xc_out - xc_in
%   shoal-only Q_off(X) of a shoal run minus that of the cape-only run of the
%              same cluster; its peak (x_x,sh, Q_s,sh) is the shoal's own
%              steering, past the cape's
%   x_tip      the first x where the ridge is wet (the end of the cape's land):
%              a predicted x_x at x_tip is pinned there, not a prediction
% PREDICTED: x_x(eps) from (4) on the measured h_ridge and H, Q_s = Q_up(x_x).
% eps is fitted to the measured x_x of the shoal runs (least squares over
% eps = 0..0.99, flagged if at the edge); cape-only runs are reported with the same eps.
%
% runs: cell of run names (cluster/label, label, or folder), as ape_budget.
%   steering_test({'preprod_test1_bathy/PT1B_Zs0_L20', 'preprod_test1_bathy/PT1B_Zs5_L20', ...})
%   steering_test('default')    the PT1B and CP bathymetry sweeps and PT2E
%   steering_test('front')      the interior-front runs against PT2E_Zs0_L10
%                               and PT2E_cape (use with 'eps', the bathy fit)
% Options:
%   'root'   sweep_output root (default: derecho scratch, or ../sweep_output)
%   'last'   days averaged at the end (default 30)
%   'strip'  relaxation strip width, km (default 20)
%   'Xmax'   largest gate, km (default 65)
%   'name'   figure/CSV name (default 'steering_test')
%   'outdir' default ../plots
%   'eps'    hold eps at this value instead of fitting it (default [], fit)
% Writes <outdir>/steering_test_<name>.png (Q_off(X) against Q_up(X) per run,
% and predicted against measured x_x and Q_s) and .csv.

ip = inputParser;
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
here = fileparts(mfilename('fullpath'));
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(here, '..', 'sweep_output'); end
addParameter(ip, 'root', root0);
addParameter(ip, 'last', 30);
addParameter(ip, 'strip', 20);
addParameter(ip, 'Xmax', 65);
addParameter(ip, 'name', 'steering_test');
addParameter(ip, 'outdir', fullfile(here, '..', 'plots'));
addParameter(ip, 'eps', []);
parse(ip, varargin{:});
o = ip.Results;
if (ischar(runs) || isstring(runs)) && strcmp(runs, 'default')
    runs = {'preprod_test1_bathy/PT1B_Zs0_L20', 'preprod_test1_bathy/PT1B_Zs5_L20', 'preprod_test1_bathy/PT1B_Zs10_L20', ...
            'preprod_test1_bathy/PT1B_Zs0_L10', 'preprod_test1_bathy/PT1B_Zs0_L15', 'preprod_test1_bathy/PT1B_cape', ...
            'capeprofile/CP_Zs0_L15', 'capeprofile/CP_Zs5_L15', 'capeprofile/CP_Zs10_L15', 'capeprofile/CP_Zs15_L15', ...
            'capeprofile/CP_Zs0_L10', 'capeprofile/CP_Zs0_L20', 'capeprofile/CP_cape', ...
            'preprod_test2_east/PT2E_Zs0_L10', 'preprod_test2_east/PT2E_cape'};
end
if (ischar(runs) || isstring(runs)) && strcmp(runs, 'front')
    runs = {'preprod_test2_east/PT2E_Zs0_L10', 'preprod_test2_east/PT2E_cape', ...
            'interior_front/IF_ideal_Zs0_L10', 'interior_front/IF_b1_Zs0_L10'};
end
if ischar(runs) || isstring(runs), runs = cellstr(runs); end
if ~isfolder(o.outdir), mkdir(o.outdir); end

R = {};
for k = 1:numel(runs)
    try
        t0 = tic; fprintf('steering_test: %s ... ', runs{k});
        R{end + 1} = one_run_(find_run_(runs{k}, o.root), o); %#ok<AGROW>
        fprintf('%.0f s\n', toc(t0));
    catch err
        fprintf('skipped (%s)\n', err.message);
    end
end
if isempty(R), error('steering_test: no runs read'); end
nr = numel(R);
iscape = cellfun(@(r) r.iscape, R)';   % column, like the tables

% ── fit eps on the shoal runs ────────────────────────────────────────────
epsv = 0:0.005:0.99;
J = zeros(size(epsv));
for e = 1:numel(epsv)
    for k = find(~iscape)'
        J(e) = J(e) + (xcross_(R{k}, epsv(e)) - R{k}.xx_meas)^2;
    end
end
[~, ie] = min(J); eps_fit = epsv(ie);
eps_edge = ie == numel(epsv) || ie == 1;
eps_held = ~isempty(o.eps);
if eps_held
    eps_fit = o.eps; eps_edge = false;
    J0 = 0; for k = find(~iscape)', J0 = J0 + (xcross_(R{k}, eps_fit) - R{k}.xx_meas)^2; end
    rms_x = sqrt(J0 / max(nnz(~iscape), 1));
else
    rms_x = sqrt(J(ie) / max(nnz(~iscape), 1));
end

% ── shoal-only steering: Q_off minus the cape twin's (same cluster) ──────
for k = 1:nr
    R{k}.dQ = nan(size(R{k}.Qoff)); R{k}.xx_sh = NaN; R{k}.Qs_sh = NaN; R{k}.twin = '';
    if R{k}.iscape, continue; end
    tw = find(iscape & cellfun(@(q) strcmp(q.cluster, R{k}.cluster), R)', 1);
    if isempty(tw) || numel(R{tw}.Qoff) ~= numel(R{k}.Qoff), continue; end
    R{k}.twin = R{tw}.label;
    R{k}.dQ = R{k}.Qoff - R{tw}.Qoff;
    [R{k}.Qs_sh, im] = max(R{k}.dQ); R{k}.xx_sh = R{k}.xg(im);
    if R{k}.Qs_sh <= 0, R{k}.Qs_sh = NaN; R{k}.xx_sh = NaN; end   % the shoal adds nothing past the cape
end

rows = cell(nr, 22);
for k = 1:nr
    r = R{k};
    xp = xcross_(r, eps_fit);
    Qp = interp1(r.X, r.Qup, xp, 'linear', NaN);
    [~, ix] = min(abs(r.X - r.xx_meas));
    [~, ib] = min(abs(r.X - r.xx_bot));
    rows(k, :) = {r.label, r.iscape, r.xtip / 1e3, r.xe / 1e3, r.xx_meas / 1e3, xp / 1e3, abs(xp - r.xtip) < 1, ...
                  r.Qs_meas, Qp, r.Qup(ix), r.Qbot(ix) / max(r.Qoff(ix), eps), r.xx_bot / 1e3, r.Qbot(ib), r.Qupb(ib), ...
                  r.xx_sh / 1e3, r.Qs_sh, r.Qin, r.Qout, r.xc_in / 1e3, r.xc_out / 1e3, r.H(ix), r.days(2)};
end
T = cell2table(rows, 'VariableNames', {'run', 'cape_only', 'x_tip_km', 'x_end_km', 'xx_meas_km', 'xx_pred_km', 'pinned_at_tip', ...
    'Qs_meas_mSv', 'Qs_pred_mSv', 'Qup_at_xx_mSv', 'bottom_frac_at_xx', 'xx_bot_km', 'Qbot_peak_mSv', 'Qupbot_at_xxbot_mSv', ...
    'xx_shoal_km', 'Qs_shoal_mSv', 'Qin_mSv', 'Qout_mSv', 'xc_in_km', 'xc_out_km', 'H_at_xx_m', 'day_end'});

if eps_held
    fprintf('\nGeometric steering test (time mean, last %g days). eps = gamma Ro_h held at %.3f (rms error in x_x %.2f km over %d shoal runs).\n', ...
            o.last, eps_fit, rms_x / 1e3, nnz(~iscape));
else
    fprintf('\nGeometric steering test (time mean, last %g days). eps = gamma Ro_h fitted on %d shoal runs: %.3f (rms error in x_x %.2f km)%s.\n', ...
            o.last, nnz(~iscape), eps_fit, rms_x / 1e3, repmat(' -- AT THE EDGE OF THE SEARCH RANGE', 1, eps_edge));
end
fprintf('Shoal runs whose prediction is not pinned at the cape tip: rms error %.2f km over %d runs.\n', ...
        sqrt(mean((T.xx_pred_km(~iscape & ~T.pinned_at_tip) - T.xx_meas_km(~iscape & ~T.pinned_at_tip)).^2)), nnz(~iscape & ~T.pinned_at_tip));
fprintf(['x_tip: end of the cape''s land; x_end: the ridge''s offshore end (last x where it stands > 1 m above H). xx: crossing point,\n' ...
         'measured (peak of Q_off) and predicted (* = pinned at x_tip). Qs (mSv): steered transport; Qup(xx): upstream transport inshore\n' ...
         'of the measured xx (eq. 8 says = Qs).\n']);
fprintf('  %-18s %4s %6s %6s %7s %8s %8s %8s %8s\n', 'run', 'cape', 'x_tip', 'x_end', 'xx_meas', 'xx_pred', 'Qs_meas', 'Qs_pred', 'Qup(xx)');
for k = 1:nr
    fprintf('  %-18s %4d %6.1f %6.1f %7.1f %7.1f%s %8.2f %8.2f %8.2f\n', T.run{k}, T.cape_only(k), T.x_tip_km(k), T.x_end_km(k), ...
            T.xx_meas_km(k), T.xx_pred_km(k), repmat('*', 1, T.pinned_at_tip(k)), T.Qs_meas_mSv(k) , T.Qs_pred_mSv(k), T.Qup_at_xx_mSv(k));
end
fprintf(['\nLower half of the column (z < -h/2): bot@xx, its share of Q_off(xx); xx_bot, Qbot: its own peak; Qupb: lower half of the\n' ...
         'upstream inflow inshore of xx_bot (eq. 8 for the lower layer). Shoal-only: Q_off minus the cape twin''s, its peak x and value.\n' ...
         'Qin, Qout: inflow and outflow transport (x < 90 km) at the south and north rows; xc: their transport centroids (km).\n']);
fprintf('  %-18s %7s %7s %7s %7s %8s %8s %7s %7s %6s %6s %6s\n', 'run', 'bot@xx', 'xx_bot', 'Qbot', 'Qupb', 'xx_sh', 'Qs_sh', ...
        'Qin', 'Qout', 'xc_in', 'xc_out', 'shift');
for k = 1:nr
    fprintf('  %-18s %7.2f %7.1f %7.2f %7.2f %8.1f %8.2f %7.1f %7.1f %6.1f %6.1f %+6.1f\n', T.run{k}, T.bottom_frac_at_xx(k), ...
            T.xx_bot_km(k), T.Qbot_peak_mSv(k), T.Qupbot_at_xxbot_mSv(k), T.xx_shoal_km(k), T.Qs_shoal_mSv(k), ...
            T.Qin_mSv(k), T.Qout_mSv(k), T.xc_in_km(k), T.xc_out_km(k), T.xc_out_km(k) - T.xc_in_km(k));
end
csv = fullfile(o.outdir, ['steering_test_' o.name '.csv']);
writetable(T, csv); fprintf('Wrote %s\n', csv);

% ── figure ───────────────────────────────────────────────────────────────
nc = min(5, nr); nrow = ceil(nr / nc);
f = figure('Color', 'w', 'Position', [30 30 330 * nc + 520, 260 * nrow + 40], 'Visible', 'off');
tl = tiledlayout(f, nrow, nc + 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:nr
    r = R{k};
    ax = nexttile(tl, (ceil(k / nc) - 1) * (nc + 2) + mod(k - 1, nc) + 1); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
    plot(ax, r.X / 1e3, r.Qup, 'k--', 'LineWidth', 1.3, 'DisplayName', 'Q_{up}(X), eq. 8');
    plot(ax, r.X / 1e3, r.Qoff, '-', 'Color', [0.85 0.3 0.1], 'LineWidth', 2, 'DisplayName', 'Q_{off}(X), upstream flank');
    plot(ax, r.X / 1e3, r.Qbot, '-', 'Color', [0.15 0.35 0.85], 'LineWidth', 1.2, 'DisplayName', 'Q_{off}, lower half');
    plot(ax, r.X / 1e3, r.Qupb, '--', 'Color', [0.15 0.35 0.85], 'LineWidth', 0.9, 'DisplayName', 'Q_{up}, lower half');
    if ~r.iscape && any(isfinite(r.dQ))
        plot(ax, r.X / 1e3, r.dQ, '-', 'Color', [0.55 0.2 0.7], 'LineWidth', 1.4, 'DisplayName', 'shoal only (minus cape twin)');
    end
    plot(ax, r.X / 1e3, r.Qio, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', 1.2, 'DisplayName', 'inflow - outflow inshore of X');
    xline(ax, r.xx_meas / 1e3, '-', 'Color', [0.85 0.3 0.1], 'HandleVisibility', 'off');
    xline(ax, r.xx_bot / 1e3, '-', 'Color', [0.15 0.35 0.85], 'HandleVisibility', 'off');
    xline(ax, xcross_(r, eps_fit) / 1e3, '--', 'Color', [0.1 0.6 0.3], 'LineWidth', 1.5, 'HandleVisibility', 'off');
    xlim(ax, [0 o.Xmax]); title(ax, strrep(r.label, '_', '\_'), 'FontSize', 10);
    if k == 1, legend(ax, 'Location', 'northwest', 'FontSize', 7); end
    if mod(k - 1, nc) == 0, ylabel(ax, 'mSv'); end
    xlabel(ax, 'gate X (km)');
end
sh = ~iscape;
ax = nexttile(tl, nc + 1, [nrow 1]); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
plot(ax, T.xx_meas_km(sh), T.xx_pred_km(sh), 'o', 'MarkerFaceColor', [0.85 0.3 0.1], 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
plot(ax, T.xx_meas_km(~sh), T.xx_pred_km(~sh), 's', 'MarkerFaceColor', [0.6 0.6 0.6], 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
pin = T.pinned_at_tip;
plot(ax, T.xx_meas_km(pin), T.xx_pred_km(pin), 'o', 'MarkerEdgeColor', [0.1 0.6 0.3], 'MarkerSize', 13, 'LineWidth', 1.2);
lim = [min([T.xx_meas_km; T.xx_pred_km]) - 2, max([T.xx_meas_km; T.xx_pred_km]) + 2]; plot(ax, lim, lim, 'k-'); axis(ax, [lim lim]);
for k = 1:nr, text(ax, T.xx_meas_km(k), T.xx_pred_km(k), ['  ' strrep(T.run{k}, '_', '\_')], 'FontSize', 7); end
xlabel(ax, 'x_\times measured (km)'); ylabel(ax, 'x_\times predicted (km)');
title(ax, {sprintf('crossing point, \\epsilon = %.3f%s', eps_fit, repmat(' (edge)', 1, eps_edge)), 'green ring: pinned at the cape tip'}, 'FontSize', 10);
ax = nexttile(tl, nc + 2, [nrow 1]); hold(ax, 'on'); box(ax, 'on'); grid(ax, 'on');
plot(ax, T.Qs_meas_mSv(sh), T.Qs_pred_mSv(sh), 'o', 'MarkerFaceColor', [0.85 0.3 0.1], 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
plot(ax, T.Qs_meas_mSv(~sh), T.Qs_pred_mSv(~sh), 's', 'MarkerFaceColor', [0.6 0.6 0.6], 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
plot(ax, T.Qs_meas_mSv, T.Qup_at_xx_mSv, 'x', 'Color', [0.15 0.35 0.85], 'MarkerSize', 8, 'LineWidth', 1.5);
qa = [T.Qs_meas_mSv; T.Qs_pred_mSv; T.Qup_at_xx_mSv];
lim = [floor(min(qa)) - 2, ceil(max(qa)) + 2]; plot(ax, lim, lim, 'k-'); axis(ax, [lim lim]);
for k = 1:nr, text(ax, T.Qs_meas_mSv(k), T.Qs_pred_mSv(k), ['  ' strrep(T.run{k}, '_', '\_')], 'FontSize', 7); end
xlabel(ax, 'Q_s measured (mSv)'); ylabel(ax, 'Q_s predicted (mSv)');
title(ax, {'steered transport', 'circles shoal, squares cape, x: Q_{up} at measured x_\times'}, 'FontSize', 10);
title(tl, sprintf(['Geometric steering test: Q_{off}(X) on the upstream flank against Q_{up}(X). Orange line: measured x_\\times; ' ...
    'blue: lower-half peak; green dashed: predicted, 1 - h_{ridge}/H = \\epsilon = %.3f. Last %g days.'], eps_fit, o.last), 'FontSize', 12);
png = fullfile(char(java.io.File(o.outdir).getCanonicalPath()), ['steering_test_' o.name '.png']);
exportgraphics(f, png, 'Resolution', 110); close(f);
fprintf('Wrote %s\n', png);
end

% ═════════════════════════════════════════════════════════════════════════
function xx = xcross_(r, ep)
% first x (offshore of the coast) where the ridge is crossable: 1 - h_ridge/H <= ep,
% with the ridge required to stand clear of the shelf before that (land counts)
ok = (1 - r.hr ./ max(r.H, 1e-3)) <= ep & r.H > 0.5;
ok(r.xg < r.x_start) = false;
i = find(ok, 1);
if isempty(i), xx = r.xg(end); else, xx = r.xg(i); end
end

function r = one_run_(d, o)
[~, folder] = fileparts(d);
r.label = regexprep(folder, '^sweep_\d+_', '');
[~, r.cluster] = fileparts(fileparts(d));
favg = dir(fullfile(d, 'time_avg_3d_*.nc')); fmeta = dir(fullfile(d, 'sweep_metadata_*.nc'));
if isempty(favg) || isempty(fmeta), error('needs time_avg_3d_*.nc and sweep_metadata_*.nc'); end
favg = fullfile(d, favg(1).name); fm = fullfile(d, fmeta(1).name);
Ly = gatt_(fm, 'Ly', NaN); y0 = gatt_(fm, 'shoal_y0', Ly / 2);
cape = gatt_(fm, 'cape_length', 0); sigma = gatt_(fm, 'sigma', 4600);
Zsh = gatt_(fm, 'Zsh', -26.3); Zs = gatt_(fm, 'Zs', NaN); tip = gatt_(fm, 'tip_depth', NaN);
bh = cape / tand(gatt_(fm, 'cape_angle', 45)); if bh <= 0, bh = 2 * sigma; end
r.iscape = (~isnan(Zs) && Zs <= -40) || (~isnan(tip) && tip <= -40 && ~isnan(Zs) && Zs <= -40);

x = double(rd_(favg, {'x_caa', 'xC', 'xc'})); y = double(rd_(favg, {'y_aca', 'yC', 'yc'}));
z = double(rd_(favg, {'z_aac', 'zC', 'zc'})); z = z(:);
dz = double(rd_(favg, {'Δz_aac'}, [])); if isempty(dz), dz = gradient(z); end; dz = dz(:);
dx = x(2) - x(1); dy = y(2) - y(1);
if isnan(Ly), Ly = max(y) + dy / 2; y0 = Ly / 2; end
s = o.strip * 1e3;
ta = double(ncread(favg, 'time')); td = ta / 86400;
use = find(ta > 0 & td >= td(end) - o.last + 1e-6); if isempty(use), use = numel(ta); end
r.days = [td(use(1)) - 10, td(use(end))];
nx = find(x <= o.Xmax * 1e3 + dx, 1, 'last'); nz = numel(z);
jc = find(y >= y0 - bh & y <= y0 + bh);            % the cape and shoal, both flanks
jf = find(y >= y0 - bh & y <= y0);                 % the upstream flank
ja = find(y >= s & y <= Ly - s);                   % the whole coast between the strips
[~, jup] = min(abs(y - (s + 1e3)));                % the upstream (inflow) row
[~, jdn] = min(abs(y - (Ly - s - 1e3)));           % the outflow row
jr = min([ja(:); jc(:); jup; jdn]) : max([ja(:); jc(:); jup; jdn]);
nxa = find(x <= 90e3, 1, 'last');                  % in/out rows: the shelf, x < 90 km
nu = pick_(favg, {'u_c', 'u'}); nv = pick_(favg, {'v_c', 'v'});
U = zeros(nx, numel(jr), nz); Vi = zeros(nxa, nz); Vo = zeros(nxa, nz);
for n = 1:numel(use)
    U = U + double(ncread(favg, nu, [1 jr(1) 1 use(n)], [nx numel(jr) nz 1])) / numel(use);
    Vi = Vi + squeeze(double(ncread(favg, nv, [1 jup 1 use(n)], [nxa 1 nz 1]))) / numel(use);
    Vo = Vo + squeeze(double(ncread(favg, nv, [1 jdn 1 use(n)], [nxa 1 nz 1]))) / numel(use);
end
Vi(squeeze(double(ncread(favg, 'T', [1 jup 1 use(end)], [nxa 1 nz 1]))) == 0) = 0;
Vo(squeeze(double(ncread(favg, 'T', [1 jdn 1 use(end)], [nxa 1 nz 1]))) == 0) = 0;
Tw = double(ncread(favg, 'T', [1 jr(1) 1 use(end)], [nx numel(jr) nz 1]));
wet = Tw ~= 0;
U(~wet) = 0;
dz3 = reshape(dz, 1, 1, []);
hcol = sum(wet .* dz3, 3);                          % column depth (nx, ny)
loc = @(j) j - jr(1) + 1;
r.xg = x(1:nx);
r.H = hcol(:, loc(jup));
r.hr = min(hcol(:, loc(jc)), [], 2);
% the ridge starts at the coast (land) and stays clear of the shelf until x_start
r.x_start = 0;
% its offshore end: last x where it stands more than 1 m above the upstream depth
iend = find(r.H - r.hr > 1, 1, 'last'); if isempty(iend), iend = 1; end
r.xe = r.xg(iend);
% gate transports (mSv): u integrated over z and over the flank's y
Uz = sum(U .* dz3, 3);                              % (nx, ny) m^2/s
Ub = sum(U .* dz3 .* (reshape(z, 1, 1, []) < -hcol / 2), 3);   % lower half of each column
r.X = r.xg;
r.Qoff = sum(Uz(:, loc(jf)), 2) * dy / 1e3;
r.Qbot = sum(Ub(:, loc(jf)), 2) * dy / 1e3;
r.Qnet = sum(Uz(:, loc(ja)), 2) * dy / 1e3;
% upstream transport inshore of X, to the cell centre (mSv); lower half too
cq = @(q) (cumsum(q) - 0.5 * q) * dx / 1e3;
qi = sum(Vi .* dz', 2); qo = sum(Vo .* dz', 2);
r.Qup = cq(qi(1:nx));
r.Qupb = cq(sum(Vi(1:nx, :) .* dz' .* (z' < -r.H / 2), 2));
r.Qio = r.Qup - cq(qo(1:nx));
r.Qin = sum(qi) * dx / 1e3; r.Qout = sum(qo) * dx / 1e3;
xa = x(1:nxa); xa = xa(:);
r.xc_in = sum(xa .* qi) / sum(qi); r.xc_out = sum(xa .* qo) / sum(qo);
% the end of the cape's land: first x where the ridge is wet
it = find(r.hr > 0, 1); if isempty(it), it = 1; end
r.xtip = r.xg(it);
% measured crossing point and steered transport: the peak of Q_off
[r.Qs_meas, im] = max(r.Qoff);
r.xx_meas = r.xg(im);
r.hr_xx = r.hr(im);
[~, ib] = max(r.Qbot); r.xx_bot = r.xg(ib);
end

function d = find_run_(name, root)
if isfolder(name), d = name; return; end
if isfolder(fullfile(root, name)), d = fullfile(root, name); return; end
[cl, lab] = fileparts(name);
if ~isempty(cl) && isfolder(fullfile(root, cl))
    c = dir(fullfile(root, cl, ['sweep_*_' lab]));  c = c([c.isdir]);
    if numel(c) == 1, d = fullfile(c.folder, c.name); return; end
    name = lab;
end
c = dir(fullfile(root, '**', ['*' name]));
c = c([c.isdir]); c = c(~ismember({c.name}, {'.', '..'}));
exact = ~cellfun(@isempty, regexp({c.name}, ['^sweep_\d+_' regexptranslate('escape', name) '$'], 'once'));
if any(exact), c = c(exact); end
if isempty(c), error('no run folder matching "%s" under %s', name, root); end
if numel(c) > 1, error('"%s" is ambiguous; pass cluster/run or a full path', name); end
d = fullfile(c.folder, c.name);
end

function val = gatt_(f, name, default)
try
    val = ncreadatt(f, '/', name); if isnumeric(val), val = double(val); end
catch
    val = default;
end
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names)
    if any(strcmp(have, names{k})), n = names{k}; return; end
end
error('none of {%s} in %s', strjoin(names, ', '), f);
end

function d = rd_(f, names, default)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
if nargin > 2, d = default; return; end
error('none of {%s} in %s', strjoin(names, ', '), f);
end
