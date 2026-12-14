function G = ps_steering(c, runs)
% G = ps_steering(c, runs)   per-run columns from steering_test's CSVs, in the order of runs
%
% Reads c.cache/steering_test/steering_test_<cluster>_v*.csv (written when
% ps_theory runs steering_test). Fields, NaN where a run is not found:
%   x_end    offshore end of the ridge (km): for cape only, the end of the
%            cape's crossable part as steering_test finds it
%   xx_meas  measured crossing point, the peak of Q_off(X) (km)
%   Qup_me   upstream inflow inshore of xx_meas (mSv)
%   pinned   the predicted crossing point is pinned at the cape tip
n = numel(runs);
G = struct('x_end', nan(n, 1), 'xx_meas', nan(n, 1), 'Qup_me', nan(n, 1), 'pinned', nan(n, 1));
D = dir(fullfile(c.cache, 'steering_test', sprintf('steering_test_%s_v*.csv', c.cluster)));
for d = D'
    R = readtable(fullfile(d.folder, d.name), 'TextType', 'char');
    for j = 1:height(R)
        rj = R.run{j};
        k = find(cellfun(@(t) strcmp(rj, t) || endsWith(rj, ['/' t]) || endsWith(rj, ['_' t]), runs), 1);
        if isempty(k), continue; end
        G.x_end(k) = R.x_end_km(j); G.xx_meas(k) = R.xx_meas_km(j); G.Qup_me(k) = R.Qup_at_xx_mSv(j);
        p = R.pinned_at_tip(j); if iscell(p), p = strcmpi(p{1}, 'true'); end; G.pinned(k) = double(p);
    end
end
if isempty(D), warning('ps_steering: no steering_test CSVs in %s', fullfile(c.cache, 'steering_test')); end
end
