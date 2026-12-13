function c = ps_config(varargin)
% c = ps_config(...)   settings shared by the paper figures (tools/paper/fig*.m)
%
% Options (every fig*.m passes its own name-value pairs through here):
%   'cluster'  sweep_output folder and plots/ subfolder (default 'paper_sweep')
%   'root'     sweep_output root (default: derecho scratch, or ../../sweep_output)
%   'outdir'   where figures go (default plots/<cluster>)
%   'span'     analysed days, [from to] (default [20 50]: the six 5-day windows
%              ending on days 25..50; the domain flushes in ~25 days)
%   'strip'    relaxation strip width at each y end, km (default 20)
%   'Xmax'     offshore end of maps and sums, km (default 90; x > 90 km is the
%              east boundary's region and is left out)
%   'eps'      geometric steering constant, held (default 0.645, the bathy fit)
%   'refresh'  recompute the per-run cache (default false)
%   'pdf'      false: write the PNG only (default true; PF_PDF=0 in the shell)
%   'exclude'  runs left out of every sweep (default: the downwelling wind runs,
%              whose east boundary upwells a front, 2026-12-13; {} keeps all)
%
% c.sweeps: the paper sweep's one-at-a-time sweeps about PS_R
% (src/sweep/params_paper_sweep.toml), each with its cape-only twins
% ('' = none). c.cache: per-run .mat files of the reduced fields (ps_fields),
% kept out of the figure folder, in <root>/../paper_cache/<cluster>/span<from>-<to>.

ip = inputParser; ip.KeepUnmatched = true;
here = fileparts(mfilename('fullpath'));
repo = fullfile(here, '..', '..');
scratch = '/glade/derecho/scratch/nguyen/unc-shoals/sweep_output';
if isfolder(scratch), root0 = scratch; else, root0 = fullfile(repo, 'sweep_output'); end
addParameter(ip, 'cluster', 'paper_sweep');
addParameter(ip, 'root', root0);
addParameter(ip, 'outdir', '');
addParameter(ip, 'span', [20 50]);
addParameter(ip, 'strip', 20);
addParameter(ip, 'Xmax', 90);
addParameter(ip, 'eps', 0.645);
addParameter(ip, 'refresh', false);
addParameter(ip, 'cache', '');          % per-run cache folder ('' = beside sweep_output)
addParameter(ip, 'pdf', true);          % false: PNG only (quick drafts; PF_PDF=0)
addParameter(ip, 'exclude', {'PS_Wm02', 'PS_Wm01', 'PS_Wm005', 'PS_Wm02_cape'});
parse(ip, varargin{:});
c = ip.Results;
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
c.ref = 'PS_R'; c.ref_cape = 'PS_cape';
c.rho0 = 1024; c.f = 8.4168e-5; c.kappa = 0.41;

sw = @(key, name, sym, unit, scale, labels, twins) struct('key', key, 'name', name, 'sym', sym, ...
    'unit', unit, 'scale', scale, 'labels', {labels}, 'twins', {twins});
c.sweeps = [ ...
    sw('Zs',  'crest depth',  'Z_s',    'm',        'linear', {'PS_R', 'PS_Zs5', 'PS_Zs10'}, {'PS_cape', 'PS_cape', 'PS_cape'}), ...
    sw('Ls',  'shoal length', 'L_s',    'km',       'linear', {'PS_L10', 'PS_R', 'PS_L20'},  {'PS_cape', 'PS_cape', 'PS_cape'}), ...
    sw('v0',  'inflow',       'v_0',    'm s^{-1}', 'linear', {'PS_v004', 'PS_R', 'PS_v015'}, {'PS_v004_cape', 'PS_cape', 'PS_v015_cape'}), ...
    sw('z0',  'roughness',    'z_0',    'm',        'log',    {'PS_fs', 'PS_R', 'PS_z3', 'PS_z2'}, {'PS_fs_cape', 'PS_cape', 'PS_z3_cape', 'PS_z2_cape'}), ...
    sw('tau', 'wind stress',  '\tau',   'N m^{-2}', 'linear', {'PS_Wm02', 'PS_Wm01', 'PS_Wm005', 'PS_R', 'PS_Wp005', 'PS_Wp01', 'PS_Wp02'}, ...
                                                              {'PS_Wm02_cape', '', '', 'PS_cape', '', '', 'PS_Wp02_cape'})];
% The Z_sh runs (PS_Zsh15, PS_Zsh40 and twins) are in the table but not in the
% paper: Z_sh is held at -26.3 m. Their h_deep also moved with Z_sh.
% Excluded runs leave their sweep, and so does their twin.
for k = 1:numel(c.sweeps)
    keep = ~ismember(c.sweeps(k).labels, c.exclude);
    c.sweeps(k).labels = c.sweeps(k).labels(keep);
    c.sweeps(k).twins = c.sweeps(k).twins(keep);
    c.sweeps(k).twins(ismember(c.sweeps(k).twins, c.exclude)) = {''};
end
end
