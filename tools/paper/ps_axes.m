function ps_axes(ax, S, varargin)
% ps_axes(ax, S, 'xlabel', .., 'ylabel', .., 'title', .., 'letter', 'a')
% Box, fonts and labels as vishoals_still.m; 'letter' puts (a) at the top left.
ip = inputParser;
addParameter(ip, 'xlabel', ''); addParameter(ip, 'ylabel', '');
addParameter(ip, 'title', ''); addParameter(ip, 'letter', '');
parse(ip, varargin{:}); o = ip.Results;
box(ax, 'on'); set(ax, 'Layer', 'top', 'LineWidth', S.lw_box, 'XColor', 'k', 'YColor', 'k', ...
    'FontSize', S.fs_ax, 'TickDir', 'out');
if ~isempty(o.xlabel), xlabel(ax, o.xlabel, 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
if ~isempty(o.ylabel), ylabel(ax, o.ylabel, 'FontSize', S.fs_lab, 'FontWeight', 'bold'); end
if ~isempty(o.title), title(ax, o.title, 'FontSize', S.fs_title, 'FontWeight', 'bold'); end
if ~isempty(o.letter)
    text(ax, 0.03, 0.97, ['(' o.letter ')'], 'Units', 'normalized', 'FontSize', S.fs_letter, ...
         'FontWeight', 'bold', 'VerticalAlignment', 'top', 'HorizontalAlignment', 'left', ...
         'BackgroundColor', 'w', 'Margin', 1);
end
end
