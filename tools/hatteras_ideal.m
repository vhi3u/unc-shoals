function z = hatteras_ideal(s, n, p)
% HATTERAS_IDEAL  idealized Cape Hatteras + Diamond Shoals bottom, in the shoal's frame
%
%   z = hatteras_ideal(s, n)        default parameters (fit to GEBCO, hatteras_ideal_3d.m)
%   z = hatteras_ideal(s, n, p)     p: a struct overriding any of the fields below
%   p = hatteras_ideal()            the default parameters
%
% s, n in km: s along the shoal axis from the cape point (offshore positive),
% n across it (positive toward the north coast). z in m, 0 on land.
%
% THE CAPE is the top of the bathymetry: a land corner with its point at
% s = 0, the coasts leaving it at p.half_angle to the -s direction on both
% sides (45 deg: the 90 deg corner at Hatteras), and NOT turning back. Every
% isobath follows it: the bottom is a function of the distance d to the
% nearest land (around the point, the distance to the point).
%
% THE BOTTOM, three pieces added together:
%   shoreface   z_c + (z_sh - z_c) (1 - exp(-d / L))         d = distance to the coast
%   break       (z_deep - z_sh) * (1 + tanh((s - s_b) / w_b)) / 2
%   shoal       lifts the bottom toward the crest line, Gaussian across (sigma):
%               crest(s) = z_0 + slope * s                    0 <= s <= s_tip
%               cosine taper to nothing over s_tip .. s_tip + taper
%               cosine taper to nothing over 0 .. -taper_in (beside the cape)
%               (it never deepens the bottom)
% then clipped to be no shallower than p.z_min (the model's 5 m minimum water
% column; -inf: no clip) except on land.

d = struct('half_angle', 45, ...       % deg, each coast to the -s axis
           'z_c', -1.0, ...            % m, depth at the shoreline
           'z_sh', -24.0, ...          % m, shelf depth far from the coast
           'L', 6.8, ...               % km, shoreface e-folding distance
           's_b', 21.0, ...            % km, shelf break (centre), along s
           'w_b', 2.0, ...             % km, tanh half-width of the break
           'z_deep', -50.0, ...        % m, below the break (the model floor)
           'z_0', -1.3, ...            % m, crest at the cape point
           'slope', -0.82, ...         % m/km, crest slope along the axis
           's_tip', 17.5, ...          % km, end of the straight crest
           'taper', 4.0, ...           % km, cosine taper beyond s_tip
           'taper_in', 3.0, ...        % km, cosine taper inshore of the point
           'sigma', 4.2, ...           % km, Gaussian half-width across
           'z_min', -5.0);             % m, shallowest water (-inf: none)
if nargin == 0, z = d; return; end
if nargin < 3, p = struct(); end
for f = fieldnames(p)', d.(f{1}) = p.(f{1}); end
p = d;

% land: the wedge s < -|n| cot(half_angle) (for 45 deg: s < -|n|)
ca = cosd(p.half_angle); sa = sind(p.half_angle);
an = abs(n);
land = s * sa + an * ca < 0;                         % behind both coast lines
% distance to the land wedge: to the nearer coast line, or to the point
% where the point is closest (in front of the corner)
dl = s * sa + an * ca;                               % perpendicular distance to the near coast line
along = -s * ca + an * sa;                           % position along that line from the point (+ = along the coast)
dist = dl;
front = along < 0;
dist(front) = hypot(s(front), n(front));
dist(land) = 0;

zb = p.z_c + (p.z_sh - p.z_c) * (1 - exp(-dist / p.L));
zb = zb + (p.z_deep - p.z_sh) * 0.5 * (1 + tanh((s - p.s_b) / p.w_b));

crest = p.z_0 + p.slope * min(max(s, 0), p.s_tip);
t = ones(size(s));
o = s > p.s_tip;
t(o) = 0.5 * (1 + cos(pi * min((s(o) - p.s_tip) / p.taper, 1)));
i = s < 0;
t(i) = 0.5 * (1 + cos(pi * min(-s(i) / p.taper_in, 1)));
lift = max(0, crest - zb) .* t .* exp(-n .^ 2 / (2 * p.sigma ^ 2));
z = zb + lift;
if isfinite(p.z_min), z = min(z, p.z_min); end
z(land) = 0;
end
