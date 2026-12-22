function q = ps_bottom(c, label)
% q = ps_bottom(c, label)   the bottom parameters of one run of the sweep table
%
% Read from c.toml (no model output), lengths in km and depths in m, for
% ps_zbot (which draws either kind of bottom). Used by pf_bathymetry,
% pf_bathymetry_gebco and pf_plan_view.
%   q.bathy     'capeprofile' (the paper sweeps; cape_length 0 = a straight
%               coast, as shoal_ds) or 'param' (the old parametric shoal,
%               shoal_ref: tools/shoal_bathymetry.m, its fields in q.param, m)
%   q.x_break   the shelf-break gate (km): cape_length + break_distance, or
%               rise_mid for 'param'
%   q.Ls        the shoal's length (km): crest_length + 2.5 in paper_sweep*
%               (their rule), else crest_length + taper_length (where the
%               shoal ends: paper_main), less x_ramp on a step shelf (from
%               the centre of the coastal ramp), or shoal_length for 'param'
% plus the capeprofile_bottom fields (for 'param' only the shared ones:
% Zs, Zsh, h_deep, sigma, cape_length = 0, y0, Ly).
persistent T toml
if isempty(T) || ~strcmp(toml, c.toml), T = read_sweep_table(c.toml); toml = c.toml; end
q = bottom_params_(T, label, ismember(c.cluster, {'paper_sweep', 'paper_sweep2'}));
end

function q = bottom_params_(T, label, oldrule)
k = find(strcmp({T.run_label}, label), 1);
if isempty(k), error('ps_bottom: %s is not in the sweep table', label); end
t = T(k); d = capeprofile_bottom();
km = @(name, def) val_(t, name, def * 1e3) / 1e3;
m = @(name, def) val_(t, name, def);
bathy = val_(t, 'bathy', 'param');
if strcmp(bathy, 'param')
    P = struct('Zs', m('Zs', -5), 'shoal_length', m('shoal_length', 40e3), 'sigma', m('sigma', 8e3), ...
               'Zsh', m('Zsh', -25), 'shelf_break_end', m('shelf_break_end', 12e3), 'rise_mid', m('rise_mid', 63.5e3), ...
               'rise_width', m('rise_width', 5e3), 'h_deep', m('h_deep', -50), 'Ly', m('Ly', 200e3));
    P.shoal_y0 = m('shoal_y0', P.Ly / 2);
    q = struct('bathy', 'param', 'param', P, 'Zs', P.Zs, 'Zsh', P.Zsh, 'h_deep', P.h_deep, 'sigma', P.sigma / 1e3, ...
               'cape_length', 0, 'y0', P.shoal_y0 / 1e3, 'Ly', P.Ly / 1e3, 'x_break', P.rise_mid / 1e3, ...
               'Ls', P.shoal_length / 1e3);
    return
end
q = struct('bathy', 'capeprofile', 'Zs', m('Zs', d.Zs), 'tip_depth', m('tip_depth', d.tip_depth), ...
    'crest_length', km('crest_length', d.crest_length), 'shoulder_length', km('shoulder_length', d.shoulder_length), ...
    'taper_length', km('taper_length', d.taper_length), 'sigma', km('sigma', d.sigma), 'Zsh', m('Zsh', d.Zsh), ...
    'shoreface_L', km('shoreface_L', d.shoreface_L), 'break_distance', km('break_distance', d.break_distance), ...
    'rise_width', km('rise_width', d.rise_width), 'h_deep', m('h_deep', d.h_deep), ...
    'cape_length', km('cape_length', d.cape_length), 'cape_angle', m('cape_angle', d.cape_angle), ...
    'y0', km('shoal_y0', 80), 'Ly', km('Ly', 160), 'shelf_profile', val_(t, 'shelf_profile', 'capeprofile'));
q.x_break = q.cape_length + q.break_distance;
% x_ramp: the centre of the coastal ramp's tanh step (km), the start of L_s on a
% step shelf (shelf_ref, 2026-12-20: the ramp is shoreface_L wide, centred at
% shoreface_L / 2); 0 else
q.x_ramp = 0; if strcmp(q.shelf_profile, 'step'), q.x_ramp = q.shoreface_L / 2; end
Ls = km('L_s', NaN);       % the table's own L_s: crest and tip follow, as sweep_driver.jl
if ~isnan(Ls), q.crest_length = q.x_ramp + Ls - q.taper_length; q.tip_depth = q.Zs; end
if oldrule, q.Ls = q.crest_length + 2.5; else, q.Ls = q.crest_length + q.taper_length - q.x_ramp; end
end

function v = val_(t, name, def)
if isfield(t, name) && ~isempty(t.(name)) && ~(isnumeric(t.(name)) && isnan(t.(name))), v = t.(name); else, v = def; end
end
