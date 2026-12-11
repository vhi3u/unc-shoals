function pf_reference_still(varargin)
% pf_reference_still(...)   paper figure: vishoals_still.m on the reference run PS_R
%
% The last daily snapshot (surface and the x-z transect through the shoal
% axis: T, S, v, Ro), clipped as vishoals' 'clipped' option. Needs the GSW
% toolbox and cmocean on the path (run_pf_reference_still.sh adds them).
% vishoals_still writes into <outdir>/aux; the result is copied to
% <outdir>/pf_reference_still.png.
% Options: as ps_config, and 'run' (default PS_R), 'day' (default Inf: the last).

ip = inputParser; ip.KeepUnmatched = true;
addParameter(ip, 'run', ''); addParameter(ip, 'day', Inf); parse(ip, varargin{:});
c = ps_config(varargin{:});
lab = ip.Results.run; if isempty(lab), lab = c.ref; end
r = ps_run(c, lab);
tmp = fullfile(c.outdir, 'aux'); if ~isfolder(tmp), mkdir(tmp); end
old = dir(fullfile(tmp, [r.tag '_day*_clipped.png'])); for k = 1:numel(old), delete(fullfile(tmp, old(k).name)); end
vishoals_still(r.tag, 'datadir', r.dir, 'outdir', tmp, 'day', ip.Results.day, 'clipped', true, 'vort', 'Ro');
d = dir(fullfile(tmp, [r.tag '_day*_clipped.png']));
if isempty(d), error('pf_reference_still: vishoals_still wrote nothing'); end
name = 'pf_reference_still'; if ~strcmp(lab, c.ref), name = [name '_' lab]; end
copyfile(fullfile(tmp, d(1).name), fullfile(c.outdir, [name '.png']));
fprintf('Wrote %s\n', fullfile(c.outdir, [name '.png']));
end
