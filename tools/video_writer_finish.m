function video_writer_finish(vw, mp4_path, avi_path, fps)
% Close the writer and use the shared converter if MATLAB wrote an AVI.

close(vw);

if isempty(avi_path)
    fprintf('Wrote MP4: %s\n', mp4_path);
    return;
end

% Remove MATLAB's library directories for the converter's child process.
% They can conflict with the libraries required by FFmpeg and Julia.
ld = strsplit(getenv('LD_LIBRARY_PATH'), ':');
ld = ld(~contains(ld, matlabroot) & ~cellfun(@isempty, ld));
script = fullfile(fileparts(mfilename('fullpath')), 'convert_avi_to_mp4.sh');
cmd = sprintf('LD_LIBRARY_PATH=%s FPS=%g bash %s %s', ...
              shell_quote(strjoin(ld, ':')), fps, shell_quote(script), shell_quote(avi_path));
[status, output] = system(cmd);
if status == 0
    fprintf('Wrote MP4: %s\n', mp4_path);
else
    warning('Video conversion failed. Kept AVI: %s\n%s', avi_path, strtrim(output));
end
end

function escaped = shell_quote(path)
quote = char(39);
escaped = [quote, strrep(path, quote, [quote, '"', quote, '"', quote]), quote];
end
