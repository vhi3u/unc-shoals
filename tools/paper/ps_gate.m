function G = ps_gate(c, label)
% G = ps_gate(c, label)   per-window time series and the mean/eddy split of the offshore export, cached
%
% For pf_equilibration and pf_qoff_eddy. Reads the run's time_avg_3d windows (5-day means; ALL
% windows, not only c.span) at the shelf-break gate x = x_line (jet_xs) between the strips, and
% the shelf box (x < x_line), cached in c.cache/qgate_<label>.mat.
%
% Time series, one value per 5-day window (G.t: the window's last day):
%   eke    shelf-mean EKE within the window, 1/2 (<uu> - <u>^2 + <vv> - <v>^2), volume mean (m^2/s^2)
%   Qoff   offshore export of the window-mean u through the gate, sum of the u > 0 cells (mSv)
%   Qnet   net export through the gate (mSv)
% Over c.span (the windows of ps_run's r.use):
%   Qmean  offshore export of the span-mean u, sum over the cells of max(ubar, 0) dA  (= ps_fields' Qsb_off)
%   Qgross the time-mean offshore export with the fluctuations, sum of <max(u, 0)> dA. An Eulerian
%          eddy volume flux <u'> is zero, so the eddies' part is in the GROSS exchange: water carried
%          offshore by an eddy and back again. <max(u, 0)> from the cell's mean and variance,
%          sigma^2 = <uu> - ubar^2 (uu is averaged every time step, so every fluctuation counts),
%          taking u Gaussian:  <max(u,0)> = ubar Phi(ubar/sigma) + sigma phi(ubar/sigma)
%   Qeddy  Qgross - Qmean: the eddies' offshore exchange (returned onshore elsewhere on the gate)
%   chk    the Gaussian check at the surface, from the 6-hourly top_*.nc snapshots (if any): the
%          exact  sum <max(u,0)> dy  of the snapshots in the span, and the Gaussian estimate from the
%          snapshots' own mean and variance (m^2/s); their ratio goes to the log.

r = ps_run(c, label);
cf = fullfile(c.cache, ['qgate_' label '.mat']);      % not gate_: explore_eke_pathways' cache
if ~c.refresh && isfile(cf)
    S = load(cf, 'G');
    if all(isfield(S.G, {'stamp', 'span', 'strip', 'Qmean', 'eke'})) && S.G.stamp == r.stamp ...
            && isequal(S.G.span, c.span) && S.G.strip == c.strip, G = S.G; G.r = r; return; end
end
fprintf('ps_gate: %s (%d windows) ... ', label, numel(r.t)); t0 = tic;
f = r.favg; nz = numel(r.z); ja = r.ja; nj = numel(ja); ix = r.ixl;
nu = pick_(f, {'u_c', 'u'}); nv = pick_(f, {'v_c', 'v'});
ns = find(r.x < r.x_line, 1, 'last');                 % the shelf box columns
rdb = @(name, m) double(ncread(f, name, [1 1 1 m], [ns numel(r.y) nz 1]));
rdg = @(name, m) squeeze(double(ncread(f, name, [ix ja(1) 1 m], [1 nj nz 1])));   % (nj, nz)
dz3 = reshape(r.dz, 1, 1, []);
dA = repmat(r.dz', nj, 1) * r.dy;                     % gate cell areas (nj, nz)
my = false(1, numel(r.y)); my(ja) = true;
nt = numel(r.t); G = struct('label', label, 'stamp', r.stamp, 'span', c.span, 'strip', c.strip, 't', r.t);
G.eke = nan(nt, 1); G.Qoff = nan(nt, 1); G.Qnet = nan(nt, 1);
ug = zeros(nj, nz); uug = zeros(nj, nz); wg = false(nj, nz); nu_ = 0;
for m = 1:nt
    T = rdb('T', m); wet = T ~= 0;
    u = rdb(nu, m); v = rdb(nv, m); uu = rdb('uu', m); vv = rdb('vv', m);
    e = 0.5 * max(uu - u .^ 2 + vv - v .^ 2, 0);
    sh = wet & my;
    G.eke(m) = sum(e .* dz3 .* sh, 'all') / sum(dz3 .* sh, 'all');
    a = rdg(nu, m); w = rdg('T', m) ~= 0; a(~w) = 0;
    q = a .* dA; G.Qoff(m) = sum(q(q > 0)) / 1e3; G.Qnet(m) = sum(q(:)) / 1e3;
    if ismember(m, r.use)
        b = rdg('uu', m); b(~w) = 0;
        ug = ug + a; uug = uug + b; wg = wg | w; nu_ = nu_ + 1;
    end
end
ug = ug / nu_; uug = uug / nu_;
sg = sqrt(max(uug - ug .^ 2, 0));
G.Qmean = sum(max(ug, 0) .* dA, 'all') / 1e3;
G.Qgross = sum(gpos_(ug, sg) .* dA .* wg, 'all') / 1e3;
G.Qeddy = G.Qgross - G.Qmean;
G.chk = [NaN NaN];
if ~isempty(r.ftop)                                    % the Gaussian check, surface snapshots
    try
        ft = r.ftop; tt = double(ncread(ft, 'time')) / 86400;
        k = find(tt > r.days(1) + 1e-6 & tt <= r.days(2) + 1e-6);
        un = pick_(ft, {'u_c', 'u'});
        U = squeeze(double(ncread(ft, un, [ix ja(1) 1 k(1)], [1 nj 1 numel(k)])));   % (nj, nk)
        mu = mean(U, 2); s = std(U, 1, 2);
        G.chk = [sum(mean(max(U, 0), 2)) * r.dy, sum(gpos_(mu, s)) * r.dy];
    catch err
        fprintf('(no surface check: %s) ', err.message);
    end
end
save(cf, 'G', '-v7.3'); G.r = r;
fprintf('%.0f s\n', toc(t0));
end

% ═════════════════════════════════════════════════════════════════════════
function p = gpos_(mu, s)
% <max(u, 0)> for u Gaussian, mean mu, standard deviation s (max(mu, 0) where s = 0)
p = max(mu, 0); k = s > 0;
z = mu(k) ./ s(k);
p(k) = mu(k) .* 0.5 .* erfc(-z / sqrt(2)) + s(k) .* exp(-z .^ 2 / 2) / sqrt(2 * pi);
end

function n = pick_(f, names)
info = ncinfo(f); have = {info.Variables.Name};
for k = 1:numel(names), if ismember(names{k}, have), n = names{k}; return; end, end
error('ps_gate: none of {%s} in %s', strjoin(names, ', '), f);
end
