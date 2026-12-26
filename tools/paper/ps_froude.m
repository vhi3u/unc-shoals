function [c1, um, ur] = ps_froude(c, r)
% [c1, um, ur] = ps_froude(c, r)   mode-1 wave speed and depth-mean speeds per column, cached
%
% Over c.span, x <= c.Xmax (nx x ny): c1 = (1/pi) int N dz (WKB, m/s) from the
% time-mean buoyancy (the model's b, else the linear EOS), N^2 < 0 set to 0;
% um the depth-mean speed of the time-mean flow |(ubar, vbar)|; ur the depth-mean
% rms speed sqrt(<uu> + <vv>). NaN on land. Cached in c.cache/froude_<label>.mat.
% Used by explore_froude and pf_froude_sweep.
% c1, the mean-flow speed and the rms speed per column (nx x ny), cached
cf = fullfile(c.cache, sprintf('froude_%s.mat', r.label));
if ~c.refresh && isfile(cf)
    Lc = load(cf, 'R');
    if Lc.R.stamp == r.stamp && isequal(Lc.R.span, c.span) && Lc.R.Xmax == c.Xmax
        c1 = Lc.R.c1; um = Lc.R.um; ur = Lc.R.ur; return;
    end
end
fprintf('ps_froude: %s (%d windows) ... ', r.label, numel(r.use)); t0 = tic;
f = r.favg; nx = r.nx; ny = numel(r.y); nz = numel(r.z); zc = r.z(:);
info = ncinfo(f); have = {info.Variables.Name};
pick = @(a) a{find(ismember(a, have), 1)};
nm = struct('u', pick({'u_c', 'u'}), 'v', pick({'v_c', 'v'}), 'uu', 'uu', 'vv', 'vv', 'T', 'T', 'S', 'S');
hasb = ismember('b', have); if hasb, nm.b = 'b'; end
fl = fieldnames(nm);
g = 9.80665;
al = getf_(r.p, 'front_alpha', 1.67e-4); be = getf_(r.p, 'front_beta', 7.8e-4);
dz3 = reshape(r.dz, 1, 1, []); dzf = reshape(diff(zc), 1, 1, []);
[c1, um, ur] = deal(nan(nx, ny));
nslab = 64;
for j1 = 1:nslab:ny
    nyc = min(nslab, ny - j1 + 1); js = j1:j1 + nyc - 1;
    A = struct(); for q = fl', A.(q{1}) = zeros(nx, nyc, nz); end
    for m = r.use(:)'
        for q = fl'
            A.(q{1}) = A.(q{1}) + double(ncread(f, nm.(q{1}), [1 j1 1 m], [nx nyc nz 1])) / numel(r.use);
        end
    end
    wet = A.T ~= 0; h = sum(wet .* dz3, 3);
    if hasb, B = A.b; else, B = g * (al * A.T - be * A.S); end
    N2 = diff(B, 1, 3) ./ dzf; both = wet(:, :, 1:end - 1) & wet(:, :, 2:end);
    N = sqrt(max(N2, 0)) .* both;
    c1(:, js) = sum(N .* dzf, 3) / pi;
    ub = sum(A.u .* wet .* dz3, 3) ./ h; vb = sum(A.v .* wet .* dz3, 3) ./ h;
    um(:, js) = hypot(ub, vb);
    ur(:, js) = sqrt(max(sum((A.uu + A.vv) .* wet .* dz3, 3) ./ h, 0));
    t = c1(:, js); t(h <= 0) = NaN; c1(:, js) = t;
end
R = struct('c1', c1, 'um', um, 'ur', ur, 'stamp', r.stamp, 'span', c.span, 'Xmax', c.Xmax, 'hasb', hasb);
save(cf, 'R', '-v7.3');
fprintf('%.0f s\n', toc(t0));
end

function v = getf_(p, name, def)
v = def;
if isfield(p, name) && isnumeric(p.(name)) && ~isempty(p.(name)) && isfinite(p.(name)(1)), v = double(p.(name)(1)); end
end
