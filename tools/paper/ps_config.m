function c = ps_config(varargin)
% c = ps_config(...)   settings shared by the paper figures (tools/paper/fig*.m)
%
% Options (every fig*.m passes its own name-value pairs through here):
%   'cluster'  sweep_output folder and plots/ subfolder (default 'paper_unified')
%   'root'     sweep_output root (default: derecho scratch, or ../../sweep_output)
%   'outdir'   where figures go (default plots/<cluster>)
%   'span'     analysed days, [from to] (default [50 80]: an 80-day run after its
%              ~50-day spin-up, six 5-day windows; a shorter run uses its own last
%              30 days, ps_run)
%   'strip'    relaxation strip width at each y end, km (default 20)
%   'Xmax'     offshore end of maps and sums, km (default 90 for paper_sweep,
%              where x > 90 km is the east boundary's region; 55 for later
%              clusters, whose east nudging strip starts at x = 55 km; 80
%              for shoal_ref, Lx = 120 km; 35 for shoal_ds, Lx = 75 km; 50 for
%              paper_main, Lx = 75 km; 80 for paper_unified, its east band's inner edge)
%   'eps'      geometric steering constant, held (default 0.645, the bathy fit)
%   'refresh'  recompute the per-run cache (default false)
%   'pdf'      false: write the PNG only (default true; PF_PDF=0 in the shell)
%   'exclude'  runs left out of every sweep (default for paper_sweep: the
%              downwelling wind runs, whose east boundary upwells a front,
%              2026-12-13; for paper_sweep_main: wind runs 10-13 while they
%              run, 2026-12-22; none otherwise; {} keeps all). ps_run refuses
%              an excluded run, so its files are never opened.
%
% c.sweeps: the one-at-a-time sweeps about the reference, each with its
% cape-only twins ('' = none). The old paper sweeps (paper_sweep, paper_sweep2;
% c.legacy): PS_R and its listed sweeps. Any other cluster: the table's first
% run is the reference, and each run that differs from it in exactly one of
% Zs, L_s, v0, wind_stress joins that sweep (ordered by value), no twins. c.cache: per-run .mat files of the reduced fields (ps_fields),
% kept out of the figure folder, in <root>/../paper_cache/<cluster>/span<from>-<to>.

ip = inputParser; ip.KeepUnmatched = true;
here = fileparts(mfilename('fullpath'));
repo = fullfile(here, '..', '..');
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(repo, 'sweep_output'); end
addParameter(ip, 'cluster', 'paper_unified');
addParameter(ip, 'root', root0);
addParameter(ip, 'outdir', '');
addParameter(ip, 'span', [50 80]);
addParameter(ip, 'strip', 20);
addParameter(ip, 'Xmax', []);          % [] = by cluster (90 or 55)
addParameter(ip, 'eps', 0.645);
addParameter(ip, 'refresh', false);
addParameter(ip, 'cache', '');          % per-run cache folder ('' = beside sweep_output)
addParameter(ip, 'pdf', true);          % false: PNG only (quick drafts; PF_PDF=0)
addParameter(ip, 'exclude', 'default');   % 'default' = by cluster
parse(ip, varargin{:});
c = ip.Results;
old = strcmp(c.cluster, 'paper_sweep');       % the first sweep (old east boundary)
c.legacy = ismember(c.cluster, {'paper_sweep', 'paper_sweep2'});   % the old PS_* sweeps
if isempty(c.Xmax), if old, c.Xmax = 90; else, c.Xmax = 55; end, end
if strcmp(c.cluster, 'shoal_ref') && isempty(ip.Results.Xmax), c.Xmax = 80; end   % its east strip starts at x = 80 km
if strcmp(c.cluster, 'shoal_ds') && isempty(ip.Results.Xmax), c.Xmax = 35; end
if strcmp(c.cluster, 'paper_main') && isempty(ip.Results.Xmax), c.Xmax = 50; end    % its east strip starts at x = 50 km
if strcmp(c.cluster, 'shelf_ref') && isempty(ip.Results.Xmax), c.Xmax = 90; end     % its east strip starts at x = 90 km
if strcmp(c.cluster, 'paper_sweep_main') && isempty(ip.Results.Xmax), c.Xmax = 90; end   % the shelf_ref setup
if strcmp(c.cluster, 'paper_unified') && isempty(ip.Results.Xmax), c.Xmax = 80; end      % its east band starts at x = 80 km
if strcmp(c.cluster, 'wind_experiments') && isempty(ip.Results.Xmax), c.Xmax = 80; end   % the paper_unified setup
if ischar(c.exclude) && strcmp(c.exclude, 'default')
    if old, c.exclude = {'PS_Wm02', 'PS_Wm01', 'PS_Wm005', 'PS_Wm02_cape'}; else, c.exclude = {}; end
    % paper_sweep_main run 16, the bare shelf (Zs = h_deep): not a point of the Zs
    % sweep, only explore_eke_pathways' no-shoal baseline (it loads it by name)
    % (paper_unified run 14 too)
    if ismember(c.cluster, {'paper_sweep_main', 'paper_unified'}), c.exclude = {'SH_ramp10_noshoal_dx250'}; end
    end
c.repo = char(java.io.File(repo).getCanonicalPath());
if isempty(c.outdir), c.outdir = fullfile(c.repo, 'plots', c.cluster); end
if ~isfolder(c.outdir), mkdir(c.outdir); end
% the per-run cache lives beside sweep_output (scratch on Derecho), not with
% the figures: <root>/../paper_cache/<cluster>/span<from>-<to>
if isempty(c.cache)
    c.cache = fullfile(fileparts(c.root), 'paper_cache', c.cluster, sprintf('span%g-%g', c.span));
end
if ~isfolder(c.cache), mkdir(c.cache); end
c.toml = fullfile(c.repo, 'src', 'sweep', ['params_' c.cluster '.toml']);
% the reference run and its cape-only twin: PS_R, PS_cape in the paper sweeps;
% elsewhere the table's first run, no twin ('': the figures compare with the
% same bottom without the shoal)
if c.legacy, c.ref = 'PS_R'; c.ref_cape = 'PS_cape';
elseif isfile(c.toml), T0 = read_sweep_table(c.toml); c.ref = T0(1).run_label; c.ref_cape = '';
else, c.ref = ''; c.ref_cape = '';    % no table (an old cluster): runs by label only, read from their metadata
end
c.rho0 = 1024; c.f = 8.4168e-5; c.kappa = 0.41;

sw = @(key, name, sym, unit, scale, labels, twins) struct('key', key, 'name', name, 'sym', sym, ...
    'unit', unit, 'scale', scale, 'labels', {labels}, 'twins', {twins});
c.sweeps = [ ...
    sw('Zs',  'shoal depth',  'Z_S',    'm',        'linear', {'PS_R', 'PS_Zs5', 'PS_Zs10'}, {'PS_cape', 'PS_cape', 'PS_cape'}), ...
    sw('Ls',  'shoal length', 'L_S',    'km',       'linear', {'PS_L10', 'PS_R', 'PS_L20'},  {'PS_cape', 'PS_cape', 'PS_cape'}), ...
    sw('v0',  'inflow',       'v_0',    'm s^{-1}', 'linear', {'PS_v004', 'PS_R', 'PS_v015'}, {'PS_v004_cape', 'PS_cape', 'PS_v015_cape'}), ...
    sw('z0',  'roughness',    'z_0',    'm',        'log',    {'PS_fs', 'PS_R', 'PS_z3', 'PS_z2'}, {'PS_fs_cape', 'PS_cape', 'PS_z3_cape', 'PS_z2_cape'}), ...
    sw('tau', 'wind stress',  '\tau',   'N m^{-2}', 'linear', {'PS_Wm02', 'PS_Wm01', 'PS_Wm005', 'PS_R', 'PS_Wp005', 'PS_Wp01', 'PS_Wp02'}, ...
                                                              {'PS_Wm02_cape', '', '', 'PS_cape', '', '', 'PS_Wp02_cape'})];
if ~c.legacy
    if isfile(c.toml), c.sweeps = table_sweeps_(c, sw); else, c.sweeps = c.sweeps([]); end
end
if c.legacy && ~old    % paper_sweep2: tau = -+0.05 with cape twins (params_paper_sweep2.toml)
    k = numel(c.sweeps);
    c.sweeps(k).labels = [{'PS_Wm05'}, c.sweeps(k).labels, {'PS_Wp05'}];
    c.sweeps(k).twins = [{'PS_Wm05_cape'}, c.sweeps(k).twins, {'PS_Wp05_cape'}];
end
% The Z_sh runs (PS_Zsh15, PS_Zsh40 and twins) are in the table but not in the
% paper: Z_sh is held at -26.3 m. Their h_deep also moved with Z_sh.
% Excluded runs leave their sweep, and so does their twin.
% A run of the table whose output is not there yet (e.g. still running on the SLURM cluster) leaves
% its sweep too, with a note, so the figures do not stop on it; once its folder is copied it is back.
% Only where the cluster folder exists (elsewhere, e.g. a local test, the sweeps stay as the table).
base = fullfile(c.root, c.cluster); gone = {};
if ~c.legacy && isfolder(base)
    for k = 1:numel(c.sweeps)
        has = cellfun(@(l) have_run_(base, l), c.sweeps(k).labels);
        gone = [gone, c.sweeps(k).labels(~has)]; %#ok<AGROW>
        c.exclude = [c.exclude, c.sweeps(k).labels(~has)];
    end
    if ~isempty(gone), fprintf('ps_config: no output yet in %s, left out: %s\n', base, strjoin(unique(gone), ', ')); end
end
for k = 1:numel(c.sweeps)
    keep = ~ismember(c.sweeps(k).labels, c.exclude);
    c.sweeps(k).labels = c.sweeps(k).labels(keep);
    c.sweeps(k).twins = c.sweeps(k).twins(keep);
    c.sweeps(k).twins(ismember(c.sweeps(k).twins, c.exclude)) = {''};
end
end

function out = table_sweeps_(c, sw)
% the one-at-a-time sweeps of a table about its first run (no twins)
T = read_sweep_table(c.toml); R = T(1);
keys = {'Zs', 'Zs', 'shoal depth', 'Z_S', 'm'; 'L_s', 'Ls', 'shoal length', 'L_S', 'km'; ...
        'v0', 'v0', 'inflow', 'v_0', 'm s^{-1}'; 'wind_stress', 'tau', 'wind stress', '\tau', 'N m^{-2}'};
skip = {'run_label', 'sim_days'};
out = sw('', '', '', '', '', {}, {}); out(1) = [];
for k = 1:size(keys, 1)
    lab = {R.run_label}; val = val_(R, keys{k, 1});
    for m = 2:numel(T)
        f = setdiff(fieldnames(T(m)), skip); d = {};
        for j = 1:numel(f)
            a = T(m).(f{j}); b = []; if isfield(R, f{j}), b = R.(f{j}); end
            if ~isequal(a, b), d{end + 1} = f{j}; end %#ok<AGROW>
        end
        if isequal(d, keys(k, 1)), lab{end + 1} = T(m).run_label; val(end + 1) = val_(T(m), keys{k, 1}); end %#ok<AGROW>
    end
    if numel(lab) < 2, continue; end
    [~, o] = sort(val); lab = lab(o);
    out(end + 1) = sw(keys{k, 2}, keys{k, 3}, keys{k, 4}, keys{k, 5}, 'linear', lab, repmat({''}, 1, numel(lab))); %#ok<AGROW>
end
end

function h = have_run_(base, label)
% the run's folder, as ps_run finds it: sweep_<NNN>_<label> (or sweep_<label>)
k = dir(fullfile(base, ['sweep_*_' label])); k = k([k.isdir]);
k = k(~cellfun(@isempty, regexp({k.name}, ['^sweep_\d+_' regexptranslate('escape', label) '$'], 'once')));
h = ~isempty(k) || isfolder(fullfile(base, ['sweep_' label]));
end

function v = val_(r, key)
if isfield(r, key), v = r.(key); elseif strcmp(key, 'wind_stress'), v = 0; else, v = NaN; end
end
