function [v, s] = ps_value(r, key)
% [v, s] = ps_value(r, key)   a run's value of a swept parameter, and its label
% key: Zs, Ls, Zsh, v0, z0, tau (as c.sweeps). Free slip: v = NaN, 'free slip'.
switch key
    case 'Zs',  v = r.Zs;    s = sprintf('Z_s = %g m', r.Zs);
    case 'Ls',  v = r.Ls_km; s = sprintf('L_s = %g km', r.Ls_km);
    case 'Zsh', v = r.Zsh;   s = sprintf('Z_{sh} = %g m', r.Zsh);
    case 'v0',  v = r.v0;    s = sprintf('v_0 = %g m s^{-1}', r.v0);
    case 'z0'
        if r.free_slip, v = NaN; s = 'free slip';
        else, v = r.z0; s = sprintf('z_0 = %s m', sci_(r.z0)); end
    case 'tau', v = r.tau;   s = sprintf('\\tau = %+g N m^{-2}', r.tau);
        if r.tau == 0, s = '\tau = 0'; end
    otherwise, error('ps_value: unknown key %s', key);
end
if r.iscape, s = [s ', cape only']; end
end

function s = sci_(x)
e = floor(log10(x)); m = x / 10 ^ e;
s = sprintf('%g\\times10^{%d}', round(m, 2), e);
end
