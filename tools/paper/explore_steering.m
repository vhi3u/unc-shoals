function explore_steering(varargin)
% explore_steering(...)   round 3: a better steering law, from the caches
%
% Round 2 (2026-12-14): eps_req (1 - h_ridge/H at the measured crossing point)
% grows only weakly with v0 (~ v0^0.28), not ~ v0 as used; and Q_s is 0.94 of
% the upstream inflow at the measured crossing point without wind (0.86-0.88
% with wind). Here the crossing point is recomputed for eps laws
%     eps = eps0 (v0 / 0.075)^m        (m = 1: the current law, capped at 0.99)
% on the analytic bottom (capeprofile_bottom, as eps_req), and
%     Q_s,pred = beta Q_up(x_x)
% with Q_up(X) the model's upstream inflow (ps_fields). Fits (grid search, rms
% log10 Q_s over the no-wind runs, free slip included):
%   current   eps0 0.645, m 1, beta 1
%   m=1 fit   eps0, beta fitted, m 1
%   power     eps0, m, beta fitted
%   const     eps0, beta fitted, m 0
% Then the shelf-break chain Q_s,pred exp(-k d) + Q_Ek,b with the best law
% (k from the no-wind no-slip runs' measured share, as pf_scalings).
% Figure plots/<cluster>/explore/explore3.png.
c = ps_config(varargin{:}); S = ps_style();
T = ps_theory(c); n = height(T);
try, r0 = ps_run(c, c.ref); xbrk = r0.x_line / 1e3; catch, xbrk = 47.5; end
G = ps_steering(c, T.run);
fs = ~cellfun(@isempty, regexp(T.run, '(^|_)fs(_|$)', 'once'));

% per run: e(x) = 1 - h_ridge/H on the model's X, and Q_up(X)
E = cell(n, 1); X = cell(n, 1); Qu = cell(n, 1);
for k = 1:n
    q = ps_fields(c, T.run{k}); p = ps_bottom(c, T.run{k});
    xk = q.X(:) / 1e3; sel = xk >= p.cape_length & xk <= xbrk;
    X{k} = xk(sel); Qu{k} = q.Qup(sel); Qu{k} = Qu{k}(:);
    E{k} = arrayfun(@(x) eps_at_(p, c, x), X{k});
end
xxof = @(k, ep) first_(X{k}, E{k} <= ep);
pred = @(k, e0, m, b) b * interp1(X{k}, Qu{k}, xxof(k, min(e0 * (T.v0(k) / 0.075) ^ m, 0.99)), 'linear', NaN);
nw = T.tau == 0;
cost = @(e0, m, b) rmsl_(arrayfun(@(k) pred(k, e0, m, b), find(nw)), T.Qs(nw));

e0g = 0.20:0.01:0.98; mg = 0:0.05:1.5;   % beta is the exact log-mean for each (eps0, m)
L = {'current', 0.645, 1, 1};
[L{2, 1:4}] = deal('m=1 fit', NaN, 1, NaN);
[L{3, 1:4}] = deal('power', NaN, NaN, NaN);
[L{4, 1:4}] = deal('const', NaN, 0, NaN);
for v = 2:4
    best = Inf; ms = mg; if isfinite(L{v, 3}), ms = L{v, 3}; end
    for e0 = e0g
        for m = ms
            % beta: the log-mean ratio for this eps law (exact for the rms in log)
            qp = arrayfun(@(k) pred(k, e0, m, 1), find(nw)); ok = qp > 0 & isfinite(qp);
            qs = T.Qs(nw); b = exp(mean(log(qs(ok) ./ qp(ok))));
            j = rmsl_(b * qp, qs);
            if j < best, best = j; L(v, 2:4) = {e0, m, b}; end
        end
    end
end
fprintf('explore_steering: eps = eps0 (v0/0.075)^m, Q_s,pred = beta Q_up(x_x); fitted on %d no-wind runs\n', nnz(nw));
fprintf('  %-8s %6s %5s %6s | rms log10 Q_s: %6s %6s %6s\n', 'law', 'eps0', 'm', 'beta', 'nowind', 'wind', 'all');
Qp = nan(n, 4);
for v = 1:4
    Qp(:, v) = arrayfun(@(k) pred(k, L{v, 2}, L{v, 3}, L{v, 4}), (1:n)');
    fprintf('  %-8s %6.3f %5.2f %6.3f | %20.3f %6.3f %6.3f\n', L{v, :}, rmsl_(Qp(nw, v), T.Qs(nw)), rmsl_(Qp(~nw, v), T.Qs(~nw)), rmsl_(Qp(:, v), T.Qs));
end
[~, vb] = min(arrayfun(@(v) rmsl_(Qp(nw, v), T.Qs(nw)), 2:4)); vb = vb + 1;
eb = min(L{vb, 2} * (T.v0 / 0.075) .^ L{vb, 3}, 0.99);
xxb = arrayfun(@(k) xxof(k, eb(k)), (1:n)');
fprintf('  best: %s\n\n  %-14s %6s %6s | %6s %6s %6s | %6s %7s %7s\n', L{vb, 1}, 'run', 'tau', 'v0', 'eps', 'xx_me', 'xx_new', 'Q_s', 'current', 'new');
for k = 1:n
    fprintf('  %-14s %6.3f %6.3f | %6.3f %6.1f %6.1f | %6.1f %7.1f %7.1f\n', T.run{k}, T.tau(k), T.v0(k), eb(k), G.xx_meas(k), xxb(k), ...
            T.Qs(k), Qp(k, 1), Qp(k, vb));
end

% shelf-break chain with the best law
fr = T.Q ./ T.Qs; d = (xbrk - G.x_end) * 1e3 ./ T.Ld0;
fit = nw & ~fs & fr > 0 & isfinite(fr) & isfinite(d);
kk = -(d(fit) \ log(fr(fit)));
ch_old = T.Qs_pred .* exp(-kk * d) + T.QEk_b; ch_new = Qp(:, vb) .* exp(-kk * d) + T.QEk_b;
fprintf('\n  shelf-break chain Q_s,pred exp(-%.3g d) + Q_Ek,b. rms log10 Q_sb,off: current %.3f, new %.3f (no wind, no slip: %.3f, %.3f; wind %.3f, %.3f)\n', ...
        kk, rmsl_(ch_old, T.Q), rmsl_(ch_new, T.Q), rmsl_(ch_old(fit), T.Q(fit)), rmsl_(ch_new(fit), T.Q(fit)), ...
        rmsl_(ch_old(~nw), T.Q(~nw)), rmsl_(ch_new(~nw), T.Q(~nw)));
fprintf('  %-14s %7s %7s %7s\n', 'run', 'Qsb_off', 'current', 'new');
for k = 1:n, fprintf('  %-14s %7.1f %7.1f %7.1f\n', T.run{k}, T.Q(k), ch_old(k), ch_new(k)); end

c.outdir = fullfile(c.outdir, 'explore'); if ~isfolder(c.outdir), mkdir(c.outdir); end
f = figure('Color', 'w', 'Position', [40 40 1850 600], 'Visible', 'off');
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ps_scatter(nexttile(tl), T, Qp(:, 1), T.Qs, S, c, 'Q_{s,pred}, current (mSv)', 'Q_s, model (mSv)', 'Flank gate, current', 'legend', true);
ps_scatter(nexttile(tl), T, Qp(:, vb), T.Qs, S, c, ['Q_{s,pred}, ' L{vb, 1} ' (mSv)'], 'Q_s, model (mSv)', ...
           sprintf('\\epsilon_0 %.2f, m %.2f, \\beta %.2f', L{vb, 2:4}));
ps_scatter(nexttile(tl), T, ch_new, T.Q, S, c, 'Q_{s,pred} e^{-k d} + Q_{Ek,b} (mSv)', 'Q_{sb,off}, model (mSv)', 'Shelf break, new law');
ps_save(f, c, 'explore3', S);
end

% ═════════════════════════════════════════════════════════════════════════
function x = first_(X, ok)
i = find(ok, 1); if isempty(i), x = X(end); else, x = X(i); end
end

function e = eps_at_(p, c, xx)
H = max(-capeprofile_bottom(xx, c.strip + 1, p), 0);
b = p.cape_length / tand(p.cape_angle);
ys = linspace(p.y0 - b, p.y0 + b, 401);
hr = min(max(-capeprofile_bottom(xx * ones(size(ys)), ys, p), 0));
e = 1 - hr / max(H, 1e-3);
end

function e = rmsl_(t, m)
t = t(:); m = m(:);
ok = isfinite(t) & isfinite(m) & t > 0 & m > 0;
e = sqrt(mean(log10(t(ok) ./ m(ok)) .^ 2));
end
