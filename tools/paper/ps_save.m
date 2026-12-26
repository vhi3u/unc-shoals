function ps_save(f, c, name, S)
% ps_save(f, c, name, S)   <c.outdir>/<name>.png at S.dpi, and <c.outdir>/pdfs/<name>.pdf;
% a figure not in the paper (S.paper_figs) in <c.outdir>/extra/ instead
% The PNG is rendered at S.dpi and tagged S.dpi_paste (its size when pasted).
% The PDF keeps lines and text as vectors; maps go in as images at S.dpi
% (a vector pcolor of 360 x 480 cells is tens of MB and slow to open).
% a figure not in the paper (S.paper_figs) goes to <outdir>/extra/
od = c.outdir; if isfield(S, 'paper_figs') && ~ismember(name, S.paper_figs), od = fullfile(od, 'extra'); end
if ~isfolder(od), mkdir(od); end
png = fullfile(od, [name '.png']);
pdf = fullfile(od, 'pdfs', [name '.pdf']);
% print, not exportgraphics: the whole canvas, not cropped to the content, so
% every figure's PNG is S.fig_w px (x S.dpi / 72) wide and its text one size
u = f.Units; f.Units = 'inches'; sz = f.Position(3:4); f.Units = u;
set(f, 'PaperUnits', 'inches', 'PaperSize', sz, 'PaperPositionMode', 'auto', 'InvertHardcopy', 'off');
print(f, png, '-dpng', sprintf('-r%d', S.dpi));
% the same pixels, tagged at S.dpi_paste: an app that pastes at the PNG's
% physical size (PowerPoint, Keynote, Word) then shows every figure at one
% scale: 6.5 in, the full text width
I = imread(png); r = S.dpi_paste / 0.0254;                          % px per metre
imwrite(I, png, 'ResolutionUnit', 'meter', 'XResolution', r, 'YResolution', r);
if isfield(c, 'pdf') && ~c.pdf, close(f); fprintf('Wrote %s (no PDF)\n', png); return; end
if ~isfolder(fileparts(pdf)), mkdir(fileparts(pdf)); end
hasmap = ~isempty(findobj(f, 'Type', 'surface')) || ~isempty(findobj(f, 'Type', 'image'));
if hasmap
    print(f, pdf, '-dpdf', '-image', sprintf('-r%d', S.dpi));
else
    print(f, pdf, '-dpdf', '-vector');
end
close(f);
fprintf('Wrote %s and %s\n', png, pdf);
end
