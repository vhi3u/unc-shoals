function pf_pv_3d(varargin)
% pf_pv_3d(...)   paper figure: the potential vorticity of the reference run's time-mean state, in 3-D
%
% As pf_conversion_overlap's 3-D view (ps_volume3d: the sand bottom, see-through
% surfaces), for the PV of the time-mean state over c.span (ps_pv_3d), against
% the resting ocean's, as an anomaly scaled by the background:
%     dq = (q - f N^2(z)) / (f N0^2)
%   'pv'  'ertel' (default) the full Ertel PV, or 'vertical' its vertical part
%         (f + zeta) b_z alone
% t: the 'pct' (99th) percentile of |dq| over the water (one scale for both
% signs). Smoothed (3-D Gaussian, 'smooth3' [5 5 3] points) for the picture only.
%   'style' 'volume' (default) a volume rendering: 'nlev' (5) nested surfaces
%           per sign from 'level' x t to 0.9 t, coloured by their value on
%           cmocean 'balance' over [-t t] and more opaque the stronger
%           (alpha 0.08 to 0.55), so |dq| < 'level' x t is clear; a
%           horizontal colorbar bottom-left with that band white; the box
%           gridded, a perspective camera, seen from offshore ('az_el' [112 24])
%           'surfaces' one red (dq > +'level' x t) and one blue (< -) surface
%           with a legend, 'az_el' [40 38]
% The log has t, the shares of the shelf's water (x < x_line) inside each
% surface, and where f q < 0 (the mean state open to symmetric instability).
% Options: as ps_config, and 'run', 'pv', 'style', 'nlev', 'level' (0.25),
% 'pct', 'smooth3', 'az_el', 'zexag' (1). Writes pf_pv_3d.png (pf_pv_3d_vertical, _surfaces).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'run', ''); addParameter(ip, 'pv', 'ertel'); addParameter(ip, 'level', 0.25);
addParameter(ip, 'pct', 99); addParameter(ip, 'smooth3', [5 5 3]); addParameter(ip, 'az_el', [40 38]);
addParameter(ip, 'zexag', 1); addParameter(ip, 'style', 'volume'); addParameter(ip, 'nlev', 5);
parse(ip, varargin{:}); o = ip.Results;
isvol = strcmp(o.style, 'volume');
if isvol && any(strcmp(ip.UsingDefaults, 'az_el')), o.az_el = [112 24]; end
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

if isvol
    % nested surfaces per sign, coloured on balance by value, opacity rising with |dq|
    a = linspace(o.level, 0.9, o.nlev); al = linspace(0.08, 0.55, o.nlev);
    cm = S.balance; nc = size(cm, 1); cv = linspace(-1, 1, nc)';
    A = {}; L = []; col = {}; o.alpha = [];
    for sg = [1 -1]
        for k = 1:o.nlev
            A{end + 1} = sg * dqs; L(end + 1) = a(k) * t; %#ok<AGROW>
            col{end + 1} = interp1(cv, cm, sg * a(k)); o.alpha(end + 1) = al(k); %#ok<AGROW>
        end
    end
    o.gridbox = true; o.persp = true; o.unlit = true;
    [f, ax] = ps_volume3d(c, S, lab, P.r, x, y, z, A, L, col, {}, ttl, o);
    cm(abs(cv) < o.level, :) = 1;                % the clear band
    colormap(ax, cm); clim(ax, [-t t]);
    tk = [-1 -o.level o.level 1] * t;
    cb = colorbar(ax, 'Location', 'manual', 'Position', [0.10 0.09 0.30 0.022], 'Orientation', 'horizontal', ...
                  'Ticks', tk, 'TickLabels', compose('%.2g', tk), 'FontSize', S.fs, 'Box', 'on');
    cb.Label.String = '\Deltaq / f N_0^2'; cb.Label.FontSize = S.fs_lab; cb.Label.FontWeight = 'bold';
    set(ax, 'Position', [0.08 0.16 0.86 0.78]);
else
    red = [0.80 0.06 0.06]; blue = [0.06 0.25 0.85];
    nms = {sprintf('\\Deltaq / f N_0^2 > +%.2g', lev), sprintf('\\Deltaq / f N_0^2 < -%.2g', lev)};
    f = ps_volume3d(c, S, lab, P.r, x, y, z, {dqs, -dqs}, [lev lev], {red, blue}, nms, ttl, o);
end

% the shares of the shelf's water (x < x_line), weighted by the cells' thickness
dz = reshape(P.r.dz, 1, 1, []); W = repmat(dz, numel(x), numel(y), 1) .* wet;
sh = repmat(x(:) < P.r.x_line / 1e3, 1, numel(y), numel(z)) & wet; n = sum(W(sh));
qq = q; qq(~wet) = 0;
fprintf('pf_pv_3d: %s, %s PV, days %g-%g; f N0^2 = %.3g s^-3, t = %.3g, surfaces at +-%.3g (%.2g t)\n', ...
        lab, o.pv, c.span, P.f * P.N0sq, t, lev, o.level);
fprintf('  share of the shelf water: dq > +%.2g %.1f%%, dq < -%.2g %.1f%%, f q < 0 %.1f%%\n', lev, ...
        100 * sum(W(sh & dqs > lev)) / n, lev, 100 * sum(W(sh & dqs < -lev)) / n, 100 * sum(W(sh & P.f * qq < 0)) / n);
nm = 'pf_pv_3d'; if isv, nm = [nm '_vertical']; end
if ~isvol, nm = [nm '_surfaces']; end
if ~isempty(o.run), nm = [nm '_' lab]; end
ps_save(f, c, nm, S);
end
