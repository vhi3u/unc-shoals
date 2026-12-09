function ic_vishoals_files(run_tag, outdir, varargin)
% IC_VISHOALS_FILES  write top_<tag>.nc and midy_<tag>.nc holding the INITIAL
% state of a PT2E-type run, so vishoals can draw t = 0 without running the model.
%
%   ic_vishoals_files('ic_nofront', d)
%   ic_vishoals_files('ic_bottom3K', d, 'front', 'bottom', 'dT', 3, 'dS', 0.3)
%   then: vishoals('ic_bottom3K', 'datadir', d, 'full_panel', true, 'clipped', true, 'mp4', false)
%
% Built from the formulas in src/flow_over_shoals_sweep.jl (sigmoid_ic = true,
% gradient_IC = false), PT2E_Zs0_L10 parameters:
%   T, S   T_south_pwl / S_south_pwl, strat_scale_T 8.59, strat_scale_S 1,
%          plus the front -dT xshape(x) G(z) (and dS), G per 'front':
%          'none' | 'surface' (exp(z/H)) | 'bottom' (1 - exp(z/H))
%   v      v0 clamp(s1 - 1 + s2) + v_tw, s1 coastal sigmoid (x = 3 km,
%          k1 = 80/150e3), s2 offshore (x = cape_length + break_distance,
%          k2 = 40/150e3). v_tw: front_tw_v for 'surface'; for 'bottom' the
%          thermal wind with v = 0 at the local bottom.
%   u = w = 0, Ro = (dv/dx)/f, KE = v^2/2. Land and immersed cells are 0
%   (vishoals masks T == 0). Two identical records, at t = 0 and 1 day.

p = inputParser;
addParameter(p, 'front', 'none');
addParameter(p, 'dT', 3.0); addParameter(p, 'dS', 0.3);
addParameter(p, 'X', 27.0); addParameter(p, 'W', 10.0); addParameter(p, 'H', 10.0);
addParameter(p, 'bp', []);   % capeprofile parameters; default PT2E_Zs0_L10
parse(p, varargin{:}); o = p.Results;

dx = 250; Lx = 95e3; Ly = 160e3; dz = 1; Lz = 50;
xc = dx/2:dx:Lx; yc = dx/2:dx:Ly; zc = -Lz+dz/2:dz:-dz/2;
Nx = numel(xc); Ny = numel(yc); Nz = numel(zc);
bp = o.bp;
if isempty(bp)
    bp = struct('Zs', 0.0, 'tip_depth', -5.25, 'crest_length', 7.5, 'shoulder_length', 1.0, ...
                'taper_length', 5.0, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
                'break_distance', 22.5, 'rise_width', 1.5, 'h_deep', -50.0, ...
                'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
end
v0 = 0.075; f = 8.42e-5; g = 9.81; alpha = 1.67e-4; beta = 7.8e-4;
Gam = beta * o.dS - alpha * o.dT;
H = o.H; X = o.X * 1e3; W = o.W * 1e3;

Tb = @(z) pwl_(z, 24.5378, 24.3073, 23.4116, 8.59);
Sb = @(z) pwl_(z, 35.5830, 35.9986, 36.1776, 1.0);
xs = @(x) 0.5 * (1 - tanh((x - X) / W));
dxs = @(x) -0.5 / W * sech((x - X) / W).^2;
switch o.front
    case 'none',    G = @(z) 0 * z;
    case 'surface', G = @(z) exp(z / H);
    case 'bottom',  G = @(z) 1 - exp(z / H);
    otherwise, error('front: none | surface | bottom');
end
xjet = (bp.cape_length + bp.break_distance) * 1e3;
vjet = @(x) v0 * min(max(1 ./ (1 + exp(-80/150e3 * (x - 3e3))) - 1 + 1 ./ (1 + exp(40/150e3 * (x - xjet))), 0), 1);
    function v = vtw_(x, z, h)
        switch o.front
            case 'none',    v = 0 * x;
            case 'surface', v = g / f * Gam * dxs(x) .* H .* exp(z / H);
            case 'bottom',  v = g / f * Gam * dxs(x) .* ((z + h) - H * (exp(z / H) - exp(-h / H)));
        end
    end

% ---- surface slice (z = -0.5) ----
[Yt, Xt] = meshgrid(yc, xc);                       % Nx x Ny
zb = capeprofile_bottom(Xt / 1e3, Yt / 1e3, bp);
h = max(-zb, 0);
wet = zb < -dz/2;
zs = -dz/2;
T = Tb(zs) - o.dT * xs(Xt) .* G(zs);
S = Sb(zs) - o.dS * xs(Xt) .* G(zs);
V = vjet(Xt) + vtw_(Xt, zs, h);
Ro = [diff(V(1:2, :)); (V(3:end, :) - V(1:end-2, :)) / 2; diff(V(end-1:end, :))] / dx / f;
top = struct('u_c', 0 * T, 'v_c', V, 'w_c', 0 * T, 'T', T, 'S', S, 'Ro', Ro, 'KE', V.^2 / 2);
for fn = fieldnames(top)', a = top.(fn{1}); a(~wet) = 0; top.(fn{1}) = reshape(a, Nx, Ny, 1); end

% ---- mid-y slice, y nearest shoal_y0 ----
[~, j0] = min(abs(yc - bp.y0 * 1e3));
[Zm, Xm] = meshgrid(zc, xc);                       % Nx x Nz
zb0 = capeprofile_bottom(xc(:) / 1e3, yc(j0) / 1e3 + 0 * xc(:), bp);
h0 = repmat(max(-zb0, 0), 1, Nz);
wetm = Zm >= repmat(max(ceil(zb0 - 0.5) + 0.5, zc(1)), 1, Nz) & repmat(zb0 < -dz/2, 1, Nz);
T = Tb(Zm) - o.dT * xs(Xm) .* G(Zm);
S = Sb(Zm) - o.dS * xs(Xm) .* G(Zm);
V = vjet(Xm) + vtw_(Xm, Zm, h0);
Ro = [diff(V(1:2, :)); (V(3:end, :) - V(1:end-2, :)) / 2; diff(V(end-1:end, :))] / dx / f;
mid = struct('u_c', 0 * T, 'v_c', V, 'w_c', 0 * T, 'T', T, 'S', S, 'Ro', Ro, 'KE', V.^2 / 2);
for fn = fieldnames(mid)', a = mid.(fn{1}); a(~wetm) = 0; mid.(fn{1}) = reshape(a, Nx, 1, Nz); end

if ~exist(outdir, 'dir'), mkdir(outdir); end
write_(fullfile(outdir, ['top_' run_tag '.nc']), top, xc, yc, zs, [Nx Ny 1]);
write_(fullfile(outdir, ['midy_' run_tag '.nc']), mid, xc, yc(j0), zc, [Nx 1 Nz]);
fprintf('%s: front %s, max |v| %.3f m/s, Ro range [%.2f %.2f] at the surface\n', run_tag, o.front, ...
        max(abs(top.v_c(:))), min(top.Ro(:)), max(top.Ro(:)));
end

function write_(fn, F, x, y, z, sz)
if isfile(fn), delete(fn); end
t = [0 86400];
dims = {'xC', sz(1), 'yC', sz(2), 'zC', sz(3), 'time', 2};
nccreate(fn, 'xC', 'Dimensions', {'xC', sz(1)}); ncwrite(fn, 'xC', x(:));
nccreate(fn, 'yC', 'Dimensions', {'yC', sz(2)}); ncwrite(fn, 'yC', y(:));
nccreate(fn, 'zC', 'Dimensions', {'zC', sz(3)}); ncwrite(fn, 'zC', z(:));
nccreate(fn, 'time', 'Dimensions', {'time', 2}); ncwrite(fn, 'time', t(:));
for fn_ = fieldnames(F)'
    nccreate(fn, fn_{1}, 'Dimensions', dims, 'Datatype', 'single');
    a = single(F.(fn_{1}));
    ncwrite(fn, fn_{1}, cat(4, a, a));
end
end

function v = pwl_(z, v1, v2, v3, s)
z1 = -5; z2 = -15; z3 = -30; d = 2.5;
v2 = v1 + s * (v2 - v1); v3 = v1 + s * (v3 - v1);
m12 = (v2 - v1) / (z2 - z1); m23 = (v3 - v2) / (z3 - z2);
w = @(z0) 0.5 * (1 - tanh((z - z0) / d));
w1 = w(z1); w2 = w(z2); w3 = w(z3);
v = v1 .* (1 - w1) + (v1 + m12 * (z - z1)) .* (w1 - w2) + (v2 + m23 * (z - z2)) .* (w2 - w3) + v3 .* w3;
end
