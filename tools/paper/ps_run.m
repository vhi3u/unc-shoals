function r = ps_run(c, label)
% r = ps_run(c, label)   one paper-sweep run: its folder, files, grid and parameters
%
% Parameters come from the run's sweep_metadata_*.nc, with the sweep table
% (c.toml) filling anything the metadata lacks. Lengths in m, except
% r.Ls_km. r.use: the time_avg_3d windows inside c.span.
%   r.iscape   cape-only twin (Zs at or below -39 m: no shoal is built)
%   r.Ls_km    shoal length, crest_length + 2.5 km (the sweep's rule), 0 for cape only
%   r.b        the cape's half-base, cape_length / tan(cape_angle)
%   r.x_line   the shelf-break gate, jet_xs (47.5 km)
%   r.nx       x cells with x <= c.Xmax

r.label = label;
if isfield(c, 'exclude') && ismember(label, c.exclude)   % e.g. a run still being written: never touch its files
    error('ps_run: %s is excluded (c.exclude), its files are not opened', label);
end
r.dir = find_run_(c, label);
fa = dir(fullfile(r.dir, 'time_avg_3d_*.nc'));
ft = dir(fullfile(r.dir, 'top_*.nc'));
fy = dir(fullfile(r.dir, 'midy_*.nc'));
fm = dir(fullfile(r.dir, 'sweep_metadata_*.nc'));
if isempty(fa), error('ps_run: no time_avg_3d_*.nc in %s', r.dir); end
r.favg = fullfile(r.dir, fa(1).name);
r.ftop = ''; if ~isempty(ft), r.ftop = fullfile(r.dir, ft(1).name); end
r.fmidy = ''; if ~isempty(fy), r.fmidy = fullfile(r.dir, fy(1).name); end
r.tag = regexprep(fa(1).name, '^time_avg_3d_(.*)\.nc$', '$1');
r.stamp = fa(1).datenum;

% ── parameters: table first, metadata over it ───────────────────────────
p = struct();
if isfile(c.toml)
    T = read_sweep_table(c.toml);
    k = find(strcmp({T.run_label}, label), 1);
    if ~isempty(k), p = T(k); end
end
if ~isempty(fm)
    fm = fullfile(r.dir, fm(1).name);
    info = ncinfo(fm);
    for a = info.Attributes
        v = a.Value; if isnumeric(v), v = double(v); end
        p.(matlab.lang.makeValidName(a.Name)) = v;
    end
end
g = @(name, def) getf_(p, name, def);
r.Zs = g('Zs', 0); r.tip = g('tip_depth', r.Zs); r.crest = g('crest_length', 0);
r.Zsh = g('Zsh', -26.3); r.h_deep = g('h_deep', -50);
r.v0 = g('v0', 0.075); r.tau = g('wind_stress', 0);
r.z0 = g('z0', 2.5e-4); r.free_slip = logical(g('free_slip', false));
r.cape_length = g('cape_length', 25e3); r.cape_angle = g('cape_angle', 34);
r.sigma = g('sigma', 4400); r.Ly = g('Ly', 160e3); r.Lx = g('Lx', 95e3);
r.y0 = g('shoal_y0', r.Ly / 2);
r.x_line = g('jet_xs', r.cape_length + g('break_distance', 22500));
r.iscape = r.Zs <= -39;
r.Ls_km = (~r.iscape) * (r.crest / 1e3 + 2.5);
Ls = g('L_s', NaN); if ~isnan(Ls), r.Ls_km = (~r.iscape) * Ls / 1e3; end   % declared (shelf_ref)
r.b = r.cape_length / tand(r.cape_angle);
r.p = p;

% ── grid and windows ────────────────────────────────────────────────────
f = r.favg;
r.x = double(rd_(f, {'x_caa', 'xC', 'xc'})); r.x = r.x(:);
r.y = double(rd_(f, {'y_aca', 'yC', 'yc'})); r.y = r.y(:);
r.z = double(rd_(f, {'z_aac', 'zC', 'zc'})); r.z = r.z(:);
dz = rd_(f, {'Δz_aac'}, []);
if isempty(dz), dz = gradient(r.z); end
r.dz = double(dz(:));
r.dx = r.x(2) - r.x(1); r.dy = r.y(2) - r.y(1);
r.nx = find(r.x <= c.Xmax * 1e3, 1, 'last');
t = double(ncread(f, 'time')) / 86400; r.t = t(:);
r.use = find(r.t > c.span(1) + 1e-6 & r.t <= c.span(2) + 1e-6);
if isempty(r.use)          % a shorter run: its own last diff(c.span) days
    r.use = find(r.t > r.t(end) - diff(c.span) + 1e-6);
    fprintf('ps_run: %s ends on day %g, before the span; using its last %g days\n', r.label, r.t(end), diff(c.span));
end
r.days = [r.t(r.use(1)) - (r.t(min(2, end)) - r.t(1)) * (numel(r.t) > 1), r.t(r.use(end))];
s = c.strip * 1e3;
[~, r.jin] = min(abs(r.y - (s + 1e3)));
[~, r.jout] = min(abs(r.y - (r.Ly - s - 1e3)));
r.ja = find(r.y >= s & r.y <= r.Ly - s);
[~, r.j0] = min(abs(r.y - r.y0));
[~, r.ixl] = min(abs(r.x - r.x_line));
end

% ═════════════════════════════════════════════════════════════════════════
function v = getf_(p, name, def)
if isfield(p, name) && ~isempty(p.(name)), v = p.(name); else, v = def; end
if islogical(v), v = double(v); end
end

function d = find_run_(c, label)
base = fullfile(c.root, c.cluster);
if ~isfolder(base), error('ps_run: no cluster folder %s', base); end
k = dir(fullfile(base, ['sweep_*_' label]));  k = k([k.isdir]);
k = k(~cellfun(@isempty, regexp({k.name}, ['^sweep_\d+_' regexptranslate('escape', label) '$'], 'once')));
if isempty(k), k = dir(fullfile(base, ['sweep_' label])); k = k([k.isdir]); end
if numel(k) ~= 1, error('ps_run: %d run folders for %s under %s', numel(k), label, base); end
d = fullfile(k.folder, k.name);
end

function d = rd_(f, names, def)
for k = 1:numel(names)
    try, d = ncread(f, names{k}); return; catch, end
end
if nargin > 2, d = def; return; end
error('ps_run: none of {%s} in %s', strjoin(names, ', '), f);
end
