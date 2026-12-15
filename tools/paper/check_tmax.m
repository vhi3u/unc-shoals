function check_tmax(varargin)
% check_tmax(...)   does T overshoot the initial range? (the bounded-tracer check)
%
% For each run: the warmest surface T of every top_*.nc snapshot, against the
% warmest water at t = 0 (the first snapshot's maximum; every nudging target
% is drawn from the same profiles, so nothing real can be warmer). Prints the
% overshoot, where and when the warmest value sits, and how many snapshots
% overshoot by more than 0.05 C. Log only, no figure.
% Options: as ps_config, and 'runs' (labels; default every run of the table).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'runs', {}); parse(ip, varargin{:}); o = ip.Results;
c = ps_config(varargin{:});
runs = o.runs;
if isempty(runs), T = read_sweep_table(c.toml); runs = {T.run_label}; end
if ischar(runs), runs = {runs}; end

fprintf('\ncheck_tmax (%s): surface T, every snapshot\n', c.cluster);
fprintf('  %-22s %8s %8s %8s %9s %9s %7s %9s\n', 'run', 'T0max', 'Tmax', 'over', 'x (km)', 'y (km)', 'day', 'n > 0.05');
for k = 1:numel(runs)
    try
        r = ps_run(c, runs{k});
        if isempty(r.ftop), fprintf('  %-22s no top_*.nc\n', runs{k}); continue; end
        f = r.ftop; info = ncinfo(f, 'T'); sz = info.Size; nd = numel(sz); nt = sz(end);
        x = double(ncread(f, info.Dimensions(1).Name)) / 1e3; y = double(ncread(f, info.Dimensions(2).Name)) / 1e3;
        tn = info.Dimensions(end).Name; t = double(ncread(f, tn)); if max(t) > 1e3, t = t / 86400; end
        st = ones(1, nd); cn = [sz(1:end - 1) 1];
        mx = zeros(nt, 1); best = -Inf; at = [NaN NaN NaN];
        for n = 1:nt
            st(end) = n; A = squeeze(double(ncread(f, 'T', st, cn)));
            A(A == 0) = NaN;                                   % land
            [mx(n), i] = max(A(:));
            if mx(n) > best, [ix, iy] = ind2sub(size(A), i); best = mx(n); at = [x(ix) y(iy) t(n)]; end
        end
        T0 = mx(1);
        fprintf('  %-22s %8.3f %8.3f %+8.3f %9.1f %9.1f %7.1f %9d\n', runs{k}, T0, best, best - T0, at, sum(mx > T0 + 0.05));
    catch err
        fprintf('  %-22s skipped (%s)\n', runs{k}, err.message);
    end
end
fprintf('  (T0max: the first snapshot''s warmest surface water; over: Tmax - T0max, C)\n');
end
