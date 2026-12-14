function ps_save(f, c, name, S)
% ps_save(f, c, name, S)   <c.outdir>/<name>.png at S.dpi, and <c.outdir>/pdfs/<name>.pdf
% The PDF keeps lines and text as vectors; maps go in as images at S.dpi
% (a vector pcolor of 360 x 480 cells is tens of MB and slow to open).
png = fullfile(c.outdir, [name '.png']);
pdf = fullfile(c.outdir, 'pdfs', [name '.pdf']);
exportgraphics(f, png, 'Resolution', S.dpi);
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
