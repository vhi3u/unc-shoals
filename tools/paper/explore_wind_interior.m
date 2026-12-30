function explore_wind_interior(varargin)
% explore_wind_interior(...)   does the interior carry the wind's current, or only the boundaries?
%
% With wind_exterior, the y ends (south strip, north inflow strip, Flather V and eta) and the
% east band (east_relax_width) are held to the exterior current of src/flow_over_shoals_sweep.jl,
%   C_d v|v| = C_d v_jet|v_jet| + tau / rho0   in each column (v_spun, spun up),
% C_d the log law at half the thinnest cell. This compares the model's depth-mean v, time mean over
% the run's last 30 days, with that exterior where nothing forces it: y 'ybox' (70-110 km for Ly 150 km,
% clear of the 20 km strips and of the shoal; by default y0 + 20 km to Ly - strip - 20 km) and x up to the east
% band's inner edge.
%   one panel per run: v-bar(x) averaged over ybox (black; grey: its range over y), the exterior
%   v_ext (red dashed), the no-wind jet v_jet (grey dotted); the east band shaded
%   log: the mean v-bar and v_ext over the shelf box (x 'xshelf', default 10-55 km) and the offshore
%   box (x 'xoff', default 65-80 km), and their difference
% The exterior is drawn for every run; for a run without wind_exterior (the paper's Wp02, Wm02) it is
% what the boundaries did NOT impose, so the gap is the cost of holding the ends to the jet.
% Default runs: the east-boundary tests (east_bc set) and the paper's Wp02, Wm02; in a table where every
% run has east_bc (paper_unified), its wind sweep, the reference included. Four panels a row. Writes
% explore_wind_interior.png (extra/).
% Options: as ps_config, 'runs' (labels), 'ybox' ([] = from each run's y0 and Ly), 'xshelf', 'xoff' (km), 'days' (30).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {}); addParameter(ip, 'ybox', []); addParameter(ip, 'xshelf', [10 55]);
addParameter(ip, 'xoff', [65 80]); addParameter(ip, 'days', 30);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
T = read_sweep_table(c.toml);
labs = o.runs;
if isempty(labs)
    % the east-boundary tests (east_bc set), then the paper's wind runs at |tau| = 0.02 (Wp02, Wm02:
    % no wind_exterior, the ends held to the no-wind jet)
    k = arrayfun(@(t) isfield(t, 'east_bc') && ~isempty(t.east_bc), T);
    w = c.sweeps(strcmp({c.sweeps.key}, 'tau'));
    if all(k) && ~isempty(w)     % every run has the east set (paper_unified): the wind sweep, the reference in it
        labs = w.labels;
    else
        labs = [{T(k).run_label}, {T(endsWith({T.run_label}, {'_Wp02', '_Wm02'})).run_label}];
    end
    labs = unique(labs, 'stable'); labs = labs(~ismember(labs, c.exclude));
end
if isempty(labs), error('explore_wind_interior: no wind_exterior runs in %s', c.toml); end
n = numel(labs); R = cell(1, n);
for k = 1:n
    try
        R{k} = one_(c, labs{k}, o);
    catch err
        fprintf('explore_wind_interior: %s skipped (%s)\n', labs{k}, err.message);
    end
end
ok = ~cellfun(@isempty, R); R = R(ok); n = numel(R);
if n == 0, error('explore_wind_interior: no run could be read'); end

nc = min(n, 4); nr = ceil(n / nc);                       % at most four panels a row
[f, pos] = ps_layout(repmat(300, 1, nc), repmat(330, 1, nr), 'gx', 40, 'gy', 110, 'margin', [100 80 30 80]);
yl = [min(cellfun(@(r) min([r.lo; r.ve]), R)), max(cellfun(@(r) max([r.hi; r.ve; r.vj]), R))];
yl = yl + [-0.1 0.1] * diff(yl);
for k = 1:n
    r = R{k}; ir = ceil(k / nc); ic = k - (ir - 1) * nc;
    ax = axes(f, 'Position', pos(ir, ic)); hold(ax, 'on');
    if r.band > 0, patch(ax, [r.Lx - r.band, r.Lx, r.Lx, r.Lx - r.band], yl([1 1 2 2]), [0.9 0.9 0.9], 'EdgeColor', 'none'); end
    fill(ax, [r.x; flipud(r.x)], [r.lo; flipud(r.hi)], [0.75 0.75 0.75], 'EdgeColor', 'none', 'FaceAlpha', 0.6);
    yline(ax, 0, 'k-', 'LineWidth', 0.5);
    h1 = plot(ax, r.x, r.vm, 'k-', 'LineWidth', S.lw);
    h2 = plot(ax, r.x, r.ve, '--', 'Color', [0.80 0.06 0.06], 'LineWidth', S.lw);
    h3 = plot(ax, r.x, r.vj, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', S.lw);
    xlim(ax, [0 r.Lx]); ylim(ax, yl);
    ps_axes(ax, S, 'xlabel', 'x (km)', 'title', r.ttl);
    if ic == 1
        ylabel(ax, 'Depth-mean v (m s^{-1})', 'FontSize', S.fs_lab, 'FontWeight', 'bold');
        if k == 1
            lg = legend(ax, [h1 h2 h3], {'Model', 'Exterior', 'No-wind jet'}, 'Location', 'southwest', ...
                        'FontSize', S.fs - 4, 'Box', 'off'); lg.ItemTokenSize = [24 18];
        end
    else
        set(ax, 'YTickLabel', []);
    end
    grid(ax, 'on'); set(ax, 'GridAlpha', 0.12);
end
ps_save(f, c, 'explore_wind_interior', S);
end

% ═════════════════════════════════════════════════════════════════════════
function q = one_(c, label, o)
r = ps_run(c, label); p = r.p; f = r.favg;
k = find(r.t > r.t(end) - o.days + 1e-6);              % the last 'days' days
nx = numel(r.x); ny = numel(r.y); nz = numel(r.z);
nv = pick_(f, {'v_c', 'v'});
V = zeros(nx, ny); H = zeros(nx, ny);
dz3 = reshape(r.dz, 1, 1, []);
for m = k(:)'
    v = double(ncread(f, nv, [1 1 1 m], [nx ny nz 1])); wet = double(ncread(f, 'T', [1 1 1 m], [nx ny nz 1])) ~= 0;
    V = V + sum(v .* wet .* dz3, 3) / numel(k); H = H + sum(wet .* dz3, 3) / numel(k);
end
vb = V ./ H; vb(H <= 0) = NaN;
yb = o.ybox;                                % default: 20 km clear of the shoal and of the north strip
if isempty(yb), yb = [r.y0 / 1e3 + 20, r.Ly / 1e3 - c.strip - 20]; end      % [70 110] for Ly 150, y0 50
jy = r.y >= yb(1) * 1e3 & r.y <= yb(2) * 1e3;
x = r.x / 1e3;
q.x = x(:); q.vm = mean(vb(:, jy), 2, 'omitnan'); q.lo = min(vb(:, jy), [], 2); q.hi = max(vb(:, jy), [], 2);
% the exterior, as src/flow_over_shoals_sweep.jl (spun up)
g = @(nm, d) getf_(p, nm, d);
v0 = abs(r.v0); tau = r.tau; z0 = g('z0', 2.5e-4);
xb = g('cape_length', 0) + g('break_distance', 63.5e3);
kc = 80 / 150e3; kb = 40 / 150e3;
vj = v0 * min(max(1 ./ (1 + exp(-kc * (r.x - 3e3))) - 1 + 1 ./ (1 + exp(kb * (r.x - xb))), 0), 1);
Cd = (0.4 / log(min(r.dz) / 2 / z0))^2;
A = vj .^ 2 + tau / 1024 / Cd;
q.vj = vj(:); q.ve = sign(A(:)) .* sqrt(abs(A(:)));
q.Lx = g('Lx', r.x(end) + r.dx / 2) / 1e3; q.band = g('east_relax_width', 0) / 1e3;
eb = g('east_bc', 'open');
nm = struct('oblique', 'Oblique east', 'wall', 'Wall east', 'open', 'Open east');
if ~isequal(g('wind_exterior', false), true) && ~isequal(g('wind_exterior', 0), 1), nm.open = 'Jet-pinned ends'; end
q.ttl = {nm.(eb), sprintf('\\tau = %g N m^{-2}', tau)};
for b = {{'shelf', o.xshelf}, {'offshore', o.xoff}}
    ix = x >= b{1}{2}(1) & x <= b{1}{2}(2);
    fprintf('explore_wind_interior: %-55s %-8s x %g-%g km: model %+.3f  exterior %+.3f  no-wind jet %+.3f m/s  (model - exterior %+.3f)\n', ...
            label, b{1}{1}, b{1}{2}, mean(q.vm(ix), 'omitnan'), mean(q.ve(ix)), mean(q.vj(ix)), mean(q.vm(ix) - q.ve(ix), 'omitnan'));
end
fprintf('explore_wind_interior: %-55s C_d %.4f, wind current sqrt(|tau|/rho0 C_d) = %.3f m/s, days %.0f-%.0f\n', ...
        label, Cd, sqrt(abs(tau) / 1024 / Cd), r.t(k(1)) - (r.t(2) - r.t(1)), r.t(k(end)));
end

function v = getf_(p, name, def)
if isfield(p, name) && ~isempty(p.(name)), v = p.(name); else, v = def; end
if isnumeric(v), v = double(v); end
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names), if ismember(names{k}, have), n = names{k}; return; end, end
error('explore_wind_interior: none of {%s} in %s', strjoin(names, ', '), f);
end
