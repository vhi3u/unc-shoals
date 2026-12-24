function pf_energy_cycle(varargin)
% pf_energy_cycle(...)   paper figure: the shelf's Lorenz energy cycle, no wind against wind
%
% One diagram per run (default: no wind, then downwelling and upwelling at
% |tau| = 'tau', 0.02 N/m^2, the nearest in the sweep table), titled as
% pf_sections_energy. Four reservoirs, as boxes with their shelf means (J/m^2):
%       MAPE ──C_PE──> EAPE
%        │C_M            │C_BC
%        v               v
%       MKE  ──C_BT──> EKE
% and the wind's work on the mean flow into MKE. Arrows point the way the
% energy goes (a negative conversion flips its arrow); their widths are in
% proportion to the conversion, one scale for every panel (the wind's arrow is
% held at the widest, its value written). Shelf means over x < x_line (the
% shelf-break gate) between the strips, time means over c.span, from
% ps_energy_maps (depth integrated, W/m^2; shown in mW/m^2):
%   C_PE  -rho0 int (<u'b'> bbar_x + <v'b'> bbar_y) / N0^2 dz
%   C_BC   rho0 int <w'b'> dz
%   C_BT  -rho0 int <u_h'u_h'> : grad_h ubar_h dz
%   C_M    rho0 int wbar (bbar - b0) dz
%   wind   tau vbar(top)
% The shelf is open (the inflow, the wake and the export carry energy across
% its edges) and dissipates, so the arrows into and out of a box need not
% balance; the log has each box's net source, the part the transport and
% the dissipation take.
% Writes pf_energy_cycle.png. Options: as ps_config; 'tau' (0.02), 'runs'
% (labels, in place of the wind trio).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'tau', 0.02); addParameter(ip, 'runs', {});
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
runs = o.runs; if isempty(runs), runs = trio_(c, o.tau); end

V = struct('r', {}, 'R', {}, 'C', {}); q = {'MAPE', 'EAPE', 'MKE', 'EKE'}; cq = {'CPE', 'CBC', 'CBT', 'CM', 'WIND'};
for k = 1:numel(runs)
    try, M = ps_energy_maps(c, runs{k});
    catch err, fprintf('pf_energy_cycle: %s left out (%s)\n', runs{k}, err.message); continue; end
    [X, Y] = ndgrid(M.x, M.y);
    sh = X < M.r.x_line & Y >= c.strip * 1e3 & Y <= max(M.y) - c.strip * 1e3 & M.h > 0;
    sm = @(a) mean(a(sh & isfinite(a)), 'omitnan');
    v.r = M.r;
    for i = 1:4, v.R.(q{i}) = sm(M.(q{i})); end                   % J/m^2
    for i = 1:5, v.C.(cq{i}) = 1e3 * sm(M.(cq{i})); end           % mW/m^2
    if ~M.hasb, v.R.EAPE = NaN; end
    V(end + 1) = v; %#ok<AGROW>
end
n = numel(V);
if n == 0, error('pf_energy_cycle: none of the runs could be read'); end
report_(V);

% one width scale for every panel, from the four conversions inside the cycle
cmax = max(cellfun(@(v) max(abs([v.CPE v.CBC v.CBT v.CM])), {V.C}));
if ~(cmax > 0), cmax = 1; end

% panels: data units 2.7 x 1.85, drawn at 600 x 411 px (equal scales)
[~, ~, L0] = ps_layout(1, 1); close(gcf);
pw = 600; ph = round(pw * 1.85 / 2.7);
[f, pos] = ps_layout(repmat(pw, 1, n), ph, 'gx', 20, 'margin', [10 50 10 L0.top + 46]);
for k = 1:n
    ax = axes(f, 'Position', pos(1, k)); hold(ax, 'on');
    draw_(ax, V(k), S, cmax);
    axis(ax, 'off'); xlim(ax, [-0.95 1.75]); ylim(ax, [-0.4 1.45]); set(ax, 'DataAspectRatio', [1 1 1]);
    th = title(ax, name_(V(k).r), 'FontSize', S.fs_title, 'FontWeight', 'bold', 'Visible', 'on');
    th.Position(1) = 0.65;                                        % over the boxes, not the wind's room
    ax.Position = pos(1, k);
end
annotation(f, 'textbox', [0 0 1 0.06], 'String', ...
    sprintf('Shelf means, days %g-%g. Reservoirs J m^{-2}; conversions mW m^{-2}', c.span), ...
    'EdgeColor', 'none', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', S.fs);
ps_save(f, c, 'pf_energy_cycle', S);
end

% ═════════════════════════════════════════════════════════════════════════
function draw_(ax, v, S, cmax)
bw = 0.72; bh = 0.40; xr = 1.3; yt = 1.05;                    % boxes, the right column, the top row
B = struct('MAPE', [0 yt], 'EAPE', [xr yt], 'MKE', [0 0], 'EKE', [xr 0]);
fc = struct('MAPE', [0.99 0.88 0.74], 'EAPE', [0.96 0.71 0.52], 'MKE', [0.80 0.88 0.98], 'EKE', [0.58 0.74 0.95]);
ac = [0.2 0.2 0.2];
w = @(c) 0.006 + 0.055 * min(abs(c) / cmax, 1);                % shaft half-width
% the conversions: from, to, label side
arrow_(ax, [bw / 2, yt], [xr - bw / 2, yt], v.C.CPE, w(v.C.CPE), ac, S, 'C_{PE}', 'above');
arrow_(ax, [xr, yt - bh / 2], [xr, bh / 2], v.C.CBC, w(v.C.CBC), ac, S, 'C_{BC}', 'right');
arrow_(ax, [bw / 2, 0], [xr - bw / 2, 0], v.C.CBT, w(v.C.CBT), ac, S, 'C_{BT}', 'below');
arrow_(ax, [0, yt - bh / 2], [0, bh / 2], v.C.CM, w(v.C.CM), ac, S, 'C_{M}', 'left');
if v.r.tau ~= 0
    arrow_(ax, [-0.93, 0], [-bw / 2, 0], v.C.WIND, w(cmax), [0.15 0.45 0.20], S, 'Wind', 'above');
end
for nm = fieldnames(B)'
    p = B.(nm{1});
    rectangle(ax, 'Position', [p(1) - bw / 2, p(2) - bh / 2, bw, bh], 'Curvature', 0.18, ...
              'FaceColor', fc.(nm{1}), 'EdgeColor', 'k', 'LineWidth', 1.2);
    val = v.R.(nm{1});
    if isfinite(val), s = sprintf('%.3g', val); else, s = 'n/a'; end
    text(ax, p(1), p(2), {nm{1}, s}, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
         'FontSize', S.fs, 'FontWeight', 'bold');
end
end

function arrow_(ax, p0, p1, val, hw, col, S, lab, side)
% a filled arrow from p0 to p1 (reversed when val < 0), shaft half-width hw,
% and its label and value on one side
if ~isfinite(val), return; end
if val < 0, [p0, p1] = deal(p1, p0); end
d = p1 - p0; L = norm(d); e = d / L; nrm = [-e(2) e(1)];
hl = min(0.11, 0.45 * L); hh = max(2.2 * hw, 0.045);         % head length, head half-width
b = p1 - hl * e;
P = [p0 + hw * nrm; b + hw * nrm; b + hh * nrm; p1; b - hh * nrm; b - hw * nrm; p0 - hw * nrm];
patch(ax, P(:, 1), P(:, 2), col, 'EdgeColor', 'none');
m = (p0 + p1) / 2; g = max(hh, 0.05) + 0.03;
s = {lab, sprintf('%.2g', abs(val))};
switch side
    case 'above', text(ax, m(1), m(2) + g, s, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', S.fs);
    case 'below', text(ax, m(1), m(2) - g, s, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', 'FontSize', S.fs);
    case 'right', text(ax, m(1) + g, m(2), s, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', 'FontSize', S.fs);
    case 'left',  text(ax, m(1) - g, m(2), s, 'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', 'FontSize', S.fs);
end
end

function report_(V)
fprintf('\npf_energy_cycle: shelf means. Reservoirs J/m^2; conversions mW/m^2 (> 0 along the arrows of the diagram)\n');
fprintf('  %-34s %8s %8s %8s %8s | %8s %8s %8s %8s %8s\n', 'run', 'MAPE', 'EAPE', 'MKE', 'EKE', 'C_PE', 'C_BC', 'C_BT', 'C_M', 'wind');
for v = V
    fprintf('  %-34s %8.3g %8.3g %8.3g %8.3g | %8.3g %8.3g %8.3g %8.3g %8.3g\n', v.r.label, v.R.MAPE, v.R.EAPE, v.R.MKE, v.R.EKE, ...
            v.C.CPE, v.C.CBC, v.C.CBT, v.C.CM, v.C.WIND);
end
fprintf('  net source of each box (in - out, mW/m^2), what transport across the shelf edges and dissipation take:\n');
fprintf('  %-34s %8s %8s %8s %8s\n', 'run', 'MAPE', 'EAPE', 'MKE', 'EKE');
for v = V
    C = v.C;
    fprintf('  %-34s %8.3g %8.3g %8.3g %8.3g\n', v.r.label, -C.CPE - C.CM, C.CPE - C.CBC, C.WIND + C.CM - C.CBT, C.CBT + C.CBC);
end
end

function s = name_(r)
% the column titles of pf_sections_energy
if r.iscape, s = 'Cape only';
elseif r.tau > 0, s = {'Upwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};
elseif r.tau < 0, s = {'Downwelling', sprintf('\\tau = %g N m^{-2}', r.tau)};
else, s = {'No wind stress', ''};
end
end

function L = trio_(c, t)
% no wind (the reference), then the downwelling and the upwelling run nearest |tau| = t
L = {c.ref};
w = c.sweeps(strcmp({c.sweeps.key}, 'tau'));
if isempty(w) || ~isfile(c.toml), return; end
T = read_sweep_table(c.toml); lab = {T.run_label}; tau = zeros(1, numel(w.labels));
for k = 1:numel(w.labels)
    r = T(find(strcmp(lab, w.labels{k}), 1)); if isfield(r, 'wind_stress'), tau(k) = r.wind_stress; end
end
for sg = [-1 1]
    i = find(sign(tau) == sg); if isempty(i), continue; end
    [~, j] = min(abs(abs(tau(i)) - t)); L{end + 1} = w.labels{i(j)}; %#ok<AGROW>
end
end
