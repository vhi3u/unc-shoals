function check_ncorner(varargin)
% check_ncorner(...)   what is happening in the offshore north corner? (log only)
%
% For each run, from the 5-day means in time_avg_3d_*.nc, x > 70 km:
%   1. every window: depth-integrated C_BC (rho0 int <w'b'> dz, as ps_energy_maps)
%      and EKE averaged over x > 80 km in y bands up to the north boundary, and
%      where the largest C_BC north of y = 90 km is. When does it start, and does it come from the
%      boundary?
%   2. last window, the column of 5 x 5 km around that largest C_BC: T against the
%      initial T, u, v, w, rms w' and b', <w'b'>, and their correlation, by depth
%   3. last window, the flow through the open ends, by position: V = int v dz in the
%      last row of cells before the north boundary against the first row at the south
%      one, and U = int u dz in the last column before the east boundary. V beyond
%      the break should be ~0 at both ends
% Options: as ps_config, and 'runs' (labels; default the cluster's reference).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {}); parse(ip, varargin{:}); runs = ip.Results.runs;
c = ps_config(varargin{:});
if isempty(runs), runs = {c.ref}; end
if ischar(runs), runs = {runs}; end
g = 9.80665;

for q = 1:numel(runs)
    r = ps_run(c, runs{q}); f = r.favg;
    al = 1.67e-4; be = 7.8e-4;
    if isfield(r.p, 'front_alpha'), al = r.p.front_alpha; be = r.p.front_beta; end
    i0 = find(r.x > 70e3, 1); x = r.x(i0:end) / 1e3; y = r.y / 1e3; Ly = r.Ly / 1e3;
    nx = numel(x); ny = numel(y); nz = numel(r.z); dz3 = reshape(r.dz, 1, 1, []);
    get_ = @(v, m) double(ncread(f, v, [i0 1 1 m], [nx ny nz 1]));
    win = find(r.t > 0.5)';
    fprintf('\n=== %s ===\n', runs{q});
    bands = [20 60; 60 100; 100 120; 120 130; 130 140; 140 Ly];
    fprintf('C_BC (mW/m^2) and EKE (J/m^2), x > 80 km, by y band (km); the strip is y > %g\n', Ly - c.strip);
    fprintf('  %5s', 'day'); fprintf(' %15s', compose("%g-%g", bands)); fprintf('   largest C_BC at x, y\n');
    for m = win
        wT = get_('wT', m); wS = get_('wS', m); w = get_('w_c', m); T = get_('T', m); S = get_('S', m);
        u = get_('u_c', m); v = get_('v_c', m); uu = get_('uu', m); vv = get_('vv', m);
        wet = T ~= 0; wb = g * (al * (wT - w .* T) - be * (wS - w .* S)); wb(~wet) = 0;
        ke = 0.5 * (uu - u .^ 2 + vv - v .^ 2); ke(~wet) = 0;
        CBC = 1e3 * c.rho0 * sum(wb .* dz3, 3); EKE = c.rho0 * sum(ke .* dz3, 3);
        fprintf('  %5.0f', r.t(m));
        for k = 1:size(bands, 1)
            j = y > bands(k, 1) & y <= bands(k, 2);
            fprintf(' %+8.4f %6.3f', mean(CBC(x > 80, j), 'all'), mean(EKE(x > 80, j), 'all'));
        end
        in = CBC; in(:, y < 90) = -Inf; [pk, i] = max(in(:)); [ix, iy] = ind2sub([nx ny], i);
        fprintf('   %+.3f at %.0f, %.0f\n', pk, x(ix), y(iy));
    end

    % 2. the column at the largest C_BC of the last window
    ww = get_('ww', m); b = get_('b', m); bb = get_('bb', m);
    ci = abs(x - x(ix)) <= 2.5; cj = abs(y - y(iy)) <= 2.5;
    wt = double(wet); wt(~wet) = NaN;                 % wet cells only
    col = @(a) squeeze(mean(a(ci, cj, :) .* wt(ci, cj, :), [1 2], 'omitnan'));
    T0 = squeeze(double(ncread(r.fmidy, 'T', [1 1 1 1], [Inf 1 Inf 1]))); [~, id] = max(sum(T0 ~= 0, 2)); T0 = T0(id, :)';
    rw = sqrt(col(max(ww - w .^ 2, 0))); rb = sqrt(col(max(bb - b .^ 2, 0))); cwb = col(wb);
    fprintf('column at x %.0f, y %.0f km (+-2.5), day %.0f window\n', x(ix), y(iy), r.t(m));
    fprintf('  %6s %8s %8s %9s %9s %10s %10s %10s %11s %6s\n', 'z (m)', 'T', 'T - T0', 'u (m/s)', 'v (m/s)', 'w (m/s)', 'rms w''', 'rms b''', '<w''b''>', 'corr');
    U = col(u); V = col(v); W = col(w); TT = col(T);
    kk = unique(round(linspace(1, nz, min(nz, 17))));
    for k = kk
        fprintf('  %6.1f %8.3f %+8.3f %+9.4f %+9.4f %+10.2e %10.2e %10.2e %+11.2e %+6.2f\n', r.z(k), TT(k), TT(k) - T0(k), ...
            U(k), V(k), W(k), rw(k), rb(k), cwb(k), cwb(k) / max(rw(k) * rb(k), realmin));
    end

    % 3. transports through the open ends (all x, last window)
    va = double(ncread(f, 'v_c', [1 1 1 m], [Inf 1 Inf 1])); vn = double(ncread(f, 'v_c', [1 ny 1 m], [Inf 1 Inf 1]));
    dzr = r.dz(:)'; Vs = squeeze(va) * dzr'; Vn = squeeze(vn) * dzr'; xa = r.x / 1e3;
    fprintf('V = int v dz (m^2/s) beside the open y ends, by x (km)\n  %-6s', 'x'); xb = 0:10:xa(end) + 1;
    fprintf(' %8s', compose("%g-%g", [xb(1:end - 1)' xb(2:end)'])); fprintf('   sum (Sv)\n');
    for e = {'south', Vs; 'north', Vn}'
        fprintf('  %-6s', e{1});
        for k = 1:numel(xb) - 1, fprintf(' %+8.3f', mean(e{2}(xa > xb(k) & xa <= xb(k + 1)))); end
        fprintf('   %.5f\n', sum(e{2}) * r.dx / 1e6);
    end
    Ue = squeeze(sum(u(end, :, :) .* dz3, 3)); yb = linspace(0, Ly, 11);
    fprintf('U = int u dz (m^2/s) beside the east boundary, by y (km)\n  %-6s', 'y');
    fprintf(' %8s', compose("%g-%g", [yb(1:end - 1)' yb(2:end)'])); fprintf('   sum (Sv)\n  %-6s', 'east');
    for k = 1:10, fprintf(' %+8.3f', mean(Ue(y > yb(k) & y <= yb(k + 1)))); end
    fprintf('   %.5f\n', sum(Ue) * r.dy / 1e6);
end
end
