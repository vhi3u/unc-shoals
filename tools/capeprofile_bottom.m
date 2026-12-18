function z = capeprofile_bottom(x, y, p)
% CAPEPROFILE_BOTTOM  the model's "capeprofile" bottom (_cp_bottom in src/dshoal_diamond.jl)
%
%   z = capeprofile_bottom(x, y, p)   x, y in km; z in m, 0 on land
%   p = capeprofile_bottom()          the defaults: the GEBCO fit on the RG layout
%
% The cape (cape_length, cape_angle), the shoreface, the break and the crest
% length are fixed; the sweep varies Zs, tip_depth, sigma and Zsh.
% Zs = tip_depth = h_deep: no shoal (the cape-only twin).
% p.shelf_profile (optional): 'capeprofile' (the default, Zsh (1 - exp(-xi/L))),
% 'tanh' (Zsh tanh(xi/L)) or 'step' (a tanh step from 0 m to Zsh over L),
% L = shoreface_L, as shelf_profile in the model.

if nargin == 0
    z = struct('Zs', 0.0, 'tip_depth', -14.8, 'crest_length', 17.0, 'shoulder_length', 1.0, ...
               'taper_length', 5.6, 'sigma', 4.4, 'Zsh', -26.3, 'shoreface_L', 4.7, ...
               'break_distance', 21.7, 'rise_width', 5.7, 'h_deep', -50.0, ...
               'cape_length', 25.0, 'cape_angle', 34.0, 'y0', 60.0);
    return
end
half_base = p.cape_length / tand(p.cape_angle);
xcst = max(0, p.cape_length * (1 - abs(y - p.y0) / half_base));
xi = x - xcst;
x_break = p.cape_length + p.break_distance;
sp = 'capeprofile'; if isfield(p, 'shelf_profile') && ~isempty(p.shelf_profile), sp = p.shelf_profile; end
brk = (p.h_deep - p.Zsh) * 0.5 * (1 + tanh((x - x_break) / p.rise_width));
switch sp
    case 'capeprofile'      % Zsh (1 - exp(-xi / L))
        z = p.Zsh * (1 - exp(-max(xi, 0) / p.shoreface_L)) + brk;
    case 'tanh'             % Zsh tanh(xi / L): 0 m at the coast, steepest there
        z = p.Zsh * tanh(max(xi, 0) / p.shoreface_L) + brk;
    case 'step'             % a tanh step from 0 m to Zsh over L (ds_shoreface)
        mid = 0.5 * p.shoreface_L; w = p.shoreface_L / 5.6;
        s0 = 0.5 * (1 + tanh(-mid / w));
        z = p.Zsh * (0.5 * (1 + tanh((max(xi, 0) - mid) / w)) - s0) / (1 - s0) + brk;
    otherwise
        error('capeprofile_bottom: shelf_profile %s not copied here (capeprofile, tanh, step)', sp);
end
if ~(p.Zs <= p.h_deep && p.tip_depth <= p.h_deep)
    s = x - p.cape_length;
    sc = min(max(s, 0), p.crest_length);
    crest = (p.Zs + (p.tip_depth - p.Zs) * sc / p.crest_length) .* (1 - exp(-max(s, 0) / p.shoulder_length));
    t = ones(size(s));
    o = s > p.crest_length; t(o) = 0.5 * (1 + cos(pi * min((s(o) - p.crest_length) / p.taper_length, 1)));
    i = s < 0; t(i) = 0.5 * (1 + cos(pi * min(-s(i) / p.taper_length, 1)));
    z = z + max(0, crest - z) .* t .* exp(-(y - p.y0) .^ 2 / (2 * p.sigma ^ 2));
end
z(xi < 0) = 0;
end
