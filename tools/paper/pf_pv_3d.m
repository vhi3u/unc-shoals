function pf_pv_3d(varargin)
% pf_pv_3d(...)   paper figure: the potential vorticity of the reference run's time-mean state, in 3-D
%
% As pf_conversion_overlap's 3-D view (ps_volume3d: the sand bottom, see-through
% surfaces), for the PV of the time-mean state over c.span (ps_pv_3d), against
% the resting ocean's, as an anomaly scaled by the background:
%     dq = (q - f N^2(z)) / (f N0^2)
%   'pv'  'ertel' (default) the full Ertel PV, or 'vertical' its vertical part
%         (f + zeta) b_z alone
% Red: dq > +'level' x t, blue: dq < -'level' x t, t the 'pct' (99th)
% percentile of |dq| over the water (one scale for both signs). Smoothed
% (3-D Gaussian, 'smooth3' [5 5 3] points) for the picture only.
% The log has t, the shares of the shelf's water (x < x_line) inside each
% surface, and where f q < 0 (the mean state open to symmetric instability).
% Options: as ps_config, and 'run', 'pv', 'level' (0.25), 'pct', 'smooth3',
% 'az_el' ([40 38]), 'zexag' (1). Writes pf_pv_3d.png (pf_pv_3d_vertical).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'run', ''); addParameter(ip, 'pv', 'ertel'); addParameter(ip, 'level', 0.25);
addParameter(ip, 'pct', 99); addParameter(ip, 'smooth3', [5 5 3]); addParameter(ip, 'az_el', [40 38]);
addParameter(ip, 'zexag', 1);
parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:}); S = ps_style();
lab = o.run; if isempty(lab), lab = c.ref; end
P = ps_pv_3d(c, lab);
x = P.x; y = P.y; z = P.z(:)';

isv = strcmp(o.pv, 'vertical');
if isv, q = P.qv; ttl = 'Potential Vorticity'; else, q = P.q; ttl = 'Ertel Potential Vorticity'; end
wet = isfinite(q);
dq = (q - reshape(P.q0, 1, 1, [])) / (P.f * P.N0sq); dq(~wet) = 0;
dqs = smooth3(dq, 'gaussian', o.smooth3);
t = max(prctile(abs(dqs(wet)), o.pct), eps); lev = o.level * t;

red = [0.80 0.06 0.06]; blue = [0.06 0.25 0.85];
nms = {sprintf('\\Deltaq / f N_0^2 > +%.2g', lev), sprintf('\\Deltaq / f N_0^2 < -%.2g', lev)};
f = ps_volume3d(c, S, lab, P.r, x, y, z, {dqs, -dqs}, [lev lev], {red, blue}, nms, ttl, o);

% the shares of the shelf's water (x < x_line), weighted by the cells' thickness
dz = reshape(P.r.dz, 1, 1, []); W = repmat(dz, numel(x), numel(y), 1) .* wet;
sh = repmat(x(:) < P.r.x_line / 1e3, 1, numel(y), numel(z)) & wet; n = sum(W(sh));
qq = q; qq(~wet) = 0;
fprintf('pf_pv_3d: %s, %s PV, days %g-%g; f N0^2 = %.3g s^-3, t = %.3g, surfaces at +-%.3g (%.2g t)\n', ...
        lab, o.pv, c.span, P.f * P.N0sq, t, lev, o.level);
fprintf('  share of the shelf water: dq > +%.2g %.1f%%, dq < -%.2g %.1f%%, f q < 0 %.1f%%\n', lev, ...
        100 * sum(W(sh & dqs > lev)) / n, lev, 100 * sum(W(sh & dqs < -lev)) / n, 100 * sum(W(sh & P.f * qq < 0)) / n);
nm = 'pf_pv_3d'; if isv, nm = [nm '_vertical']; end
if ~isempty(o.run), nm = [nm '_' lab]; end
ps_save(f, c, nm, S);
end
