function hs = capeprofile_surf(ax, X, Y, Z, p, vexag, vw, ttl)
% CAPEPROFILE_SURF  one capeprofile bottom in 3-D, in the style of diamond_shoals_3d
%   X, Y (km), Z (m, 0 on land), p the parameters (capeprofile_bottom), vexag
%   the vertical exaggeration, vw [azimuth elevation], ttl the title.
hold(ax, 'on');
land = Z >= 0;
zf = p.h_deep;
cm = depth_cmap_();
idx = round(1 + (size(cm, 1) - 1) * (Z - zf) / (0 - zf));
idx = min(max(idx, 1), size(cm, 1));
RGB = reshape(cm(idx, :), [size(Z) 3]);
sand = reshape([0.82 0.74 0.58], 1, 1, 3);
RGB(repmat(land, 1, 1, 3)) = repmat(sand, nnz(land), 1, 1);
hs = surf(ax, X, Y, Z, RGB, 'EdgeColor', 'none', 'FaceColor', 'interp');
colormap(ax, cm); clim(ax, [zf 0]);
cb = colorbar(ax); cb.Label.String = 'depth (m)';
for lev = [-5 -10 -15 -20 -25 -30 -40]
    Cm = contourc(X(1, :), Y(:, 1), Z, [lev lev]);
    k = 1;
    while k < size(Cm, 2)
        npt = Cm(2, k); xy = Cm(:, k+1:k+npt); k = k + npt + 1;
        if npt < 15, continue; end
        plot3(ax, xy(1, :), xy(2, :), lev * ones(1, npt) + 0.3, 'k-', 'LineWidth', 0.5);
    end
end
plot3(ax, p.cape_length, p.y0, 1, 'kp', 'MarkerSize', 16, 'MarkerFaceColor', 'y');
daspect(ax, [1 1 1 / vexag * 1000]);
axis(ax, 'tight'); zlim(ax, [zf 5]);
view(ax, vw);
lighting(ax, 'gouraud'); camlight(ax, 'headlight'); material(hs, 'dull');
xlabel(ax, 'x (km)'); ylabel(ax, 'y (km)'); zlabel(ax, 'z (m)');
title(ax, ttl); grid(ax, 'on'); box(ax, 'on');
end

function cm = depth_cmap_()
% as diamond_shoals_3d: deep navy -> blue -> teal -> pale sand at the surface
c = [0.05 0.10 0.30; 0.10 0.30 0.60; 0.15 0.55 0.75; 0.40 0.75 0.75; 0.75 0.90 0.80; 0.97 0.95 0.80];
cm = interp1(linspace(0, 1, size(c, 1)), c, linspace(0, 1, 256));
end
