function z = ps_zbot(q, x, y, varargin)
% z = ps_zbot(q, x, y)            the model bottom of q (ps_bottom), x, y in km, z in m (0 on land)
% z = ps_zbot(q, x, y, 'noshoal') the same bottom without the shoal: the cape
%                                 only (capeprofile) or the bare shelf ('param')
%
% 'capeprofile': capeprofile_bottom.m, the MATLAB copy of the model's bottom
% (cape_length 0 = a straight coast). 'param': shoal_bathymetry.m, the copy of
% the old parametric bottom (src/dshoal_vn_param.jl).
noshoal = any(strcmp(varargin, 'noshoal'));
switch q.bathy
    case 'capeprofile'
        if noshoal, q.Zs = q.h_deep; q.tip_depth = q.h_deep; end
        z = capeprofile_bottom(x, y, q);
    case 'param'
        if noshoal, y = q.y0 + 0 * y + 8 * q.sigma; end   % the straight coast's bare shelf, far from the shoal
        z = shoal_bathymetry(x * 1e3, y * 1e3, q.param);
        z(x < 0) = 0;
    otherwise
        error('ps_zbot: unknown bathymetry %s', q.bathy);
end
end
