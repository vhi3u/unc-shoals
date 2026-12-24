function ps_save(f, c, name, S)
% ps_save(f, c, name, S)   <c.outdir>/<name>.png at S.dpi, and <c.outdir>/pdfs/<name>.pdf
% The PNG is rendered at S.dpi and tagged S.dpi_paste (its size when pasted).
% The PDF keeps lines and text as vectors; maps go in as images at S.dpi
% (a vector pcolor of 360 x 480 cells is tens of MB and slow to open).
png = fullfile(c.outdir, [name '.png']);
pdf = fullfile(c.outdir, 'pdfs', [name '.pdf']);
exportgraphics(f, png, 'Resolution', S.dpi);
% the same pixels, tagged at S.dpi_paste: an app that pastes at the PNG's
% physical size (PowerPoint, Keynote, Word) then shows every figure at one
% scale, and the widest (pf_reference_still, 11.6 in) still fits a slide
I = imread(png); r = S.dpi_paste / 0.0254;                          % px per metre
imwrite(I, png, 'ResolutionUnit', 'meter', 'XResolution', r, 'YResolution', r);
if isfield(c, 'pdf') && ~c.pdf, close(f); fprintf('Wrote %s (no PDF)\n', png); return; end
if ~isfolder(fileparts(pdf)), mkdir(fileparts(pdf)); end
hasmap = ~isempty(findobj(f, 'Type', 'surface')) || ~isempty(findobj(f, 'Type', 'image'));
if hasmap
    exportgraphics(f, pdf, 'ContentType', 'image', 'Resolution', S.dpi);
else
    exportgraphics(f, pdf, 'ContentType', 'vector');
end
close(f);
fprintf('Wrote %s and %s\n', png, pdf);
end
