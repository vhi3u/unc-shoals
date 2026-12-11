function q = ps_bottom(c, label)
% q = ps_bottom(c, label)   the capeprofile_bottom parameters of one run of the sweep table
%
% Read from c.toml (no model output), lengths in km and depths in m as
% capeprofile_bottom.m wants them, plus y0 and Ly. Used by pf_bathymetry and
% pf_plan_view.
persistent T toml
if isempty(T) || ~strcmp(toml, c.toml), T = read_sweep_table(c.toml); toml = c.toml; end
q = bottom_params_(T, label);
end

function q = bottom_params_(T, label)
k = find(strcmp({T.run_label}, label), 1);
if isempty(k), error('ps_bottom: %s is not in the sweep table', label); end
t = T(k); d = capeprofile_bottom();
km = @(name, def) val_(t, name, def * 1e3) / 1e3;
m = @(name, def) val_(t, name, def);
q = struct('Zs', m('Zs', d.Zs), 'tip_depth', m('tip_depth', d.tip_depth), ...
    'crest_length', km('crest_length', d.crest_length), 'shoulder_length', km('shoulder_length', d.shoulder_length), ...
    'taper_length', km('taper_length', d.taper_length), 'sigma', km('sigma', d.sigma), 'Zsh', m('Zsh', d.Zsh), ...
    'shoreface_L', km('shoreface_L', d.shoreface_L), 'break_distance', km('break_distance', d.break_distance), ...
    'rise_width', km('rise_width', d.rise_width), 'h_deep', m('h_deep', d.h_deep), ...
    'cape_length', km('cape_length', d.cape_length), 'cape_angle', m('cape_angle', d.cape_angle), ...
    'y0', km('shoal_y0', 80), 'Ly', km('Ly', 160));
end

function v = val_(t, name, def)
if isfield(t, name) && ~isempty(t.(name)) && ~(isnumeric(t.(name)) && isnan(t.(name))), v = t.(name); else, v = def; end
end
