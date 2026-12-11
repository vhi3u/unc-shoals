function S = ps_style()
% S = ps_style()   the paper figures' look, matched to vishoals_still.m
%
% Fonts: one size, S.fs = 18 (vishoals' largest), for ticks, labels (bold),
% titles (bold), colorbars, panel letters and annotations; S.fs_small = 14
% for contour labels and crowded legends.
% Boxes on, line width 0.8, black axes. Land and immersed cells gray
% [0.9 0.9 0.9] as vishoals' XZ panels. Colormaps as vishoals: cmocean
% 'thermal' (T), 'haline' (S), 'balance' (u, v, w, Ro, streamfunctions,
% anomalies), pmkmp 'swtth' (KE, EKE), and cmocean 'deep' for depth.
% Without the toolboxes (off the HPC) they fall back to MATLAB maps.
% Sweep members are coloured along cmocean 'thermal' (S.seq(n)), the
% reference run PS_R in black, cape-only twins dashed and open.

S.fs = 18;                          % THE font size of every paper figure: change it here
S.fs_ax = S.fs; S.fs_lab = S.fs; S.fs_title = S.fs; S.fs_cb = S.fs; S.fs_letter = S.fs;
S.fs_text = S.fs;                   % annotations, legends
S.fs_small = S.fs - 4;              % dense labels: contour labels, crowded legends
S.lw_box = 0.8; S.lw = 1.8; S.ms = 8;
S.land = [0.9 0.9 0.9];
S.sand = [0.87 0.78 0.60];         % land in the bathymetry figures
S.sand_dark = [0.66 0.55 0.38];    % its cut faces
S.shoal = [0.90 0.40 0.05];        % the shoal, hatched
S.iso = [0.35 0.35 0.35];           % isobaths
S.gate = [0.15 0.15 0.15];          % gates, dashed
S.ref = [0 0 0];
S.cape = [0.45 0.45 0.45];
S.dpi = 300;
S.thermal = cmap_('thermal'); S.haline = cmap_('haline'); S.balance = cmap_('balance');
S.ke = cmap_('ke'); S.deep = cmap_('deep');
S.seq = @(n) seq_(n);
end

function c = seq_(n)
m = cmap_('thermal');
if n == 1, c = m(round(0.25 * end), :); return; end
c = m(round(linspace(0.12, 0.82, n) * size(m, 1)), :);
end

function m = cmap_(name)
try
    switch name
        case 'ke', m = pmkmp(256, 'swtth');
        otherwise, m = cmocean(name, 256);
    end
catch
    switch name
        case 'thermal', m = hot(256);
        case 'haline', m = winter(256);
        case 'balance', m = diverging_();
        case 'ke', m = turbo(256);
        case 'deep', m = flipud(parula(256));
    end
end
end

function m = diverging_()
t = linspace(0, 1, 128)';
b = [0.09 0.25 0.55]; r = [0.55 0.10 0.10]; w = [1 1 1];
m = [b + (w - b) .* t; w + (r - w) .* t];
end
