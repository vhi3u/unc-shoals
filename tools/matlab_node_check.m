function ok = matlab_node_check(outdir)
% ok = matlab_node_check(outdir)
%
% Can this node run our MATLAB post-processing headless? Checks what
% vishoals.m and the analysis scripts need, in order:
%   1  MATLAB starts, with a license (version, license('inuse'))
%   2  NetCDF reading (ncread on a file written here)
%   3  an invisible figure renders and exports (exportgraphics -> PNG)
%   4  getframe on an invisible figure (what the movie writer captures)
%   5  VideoWriter, Motion JPEG AVI (vishoals' fallback)
%   6  VideoWriter, MPEG-4 (not available on the login nodes: expected FAIL
%      on Linux without the codec; run_vishoals.sh then converts the AVI)
% Prints PASS/FAIL per check and returns true if 1-5 pass. Writes its test
% files under outdir (default tempdir).
%
% On a GPU node (interactive job, see the commit / README notes):
%   source tools/load_matlab.sh video && cd tools && matlab -batch "matlab_node_check;"
% locally:
%   matlab -batch "matlab_node_check;"

if nargin < 1 || isempty(outdir), outdir = tempdir; end
if ~isfolder(outdir), mkdir(outdir); end
res = struct('name', {}, 'ok', {}, 'msg', {});

    function check(name, fn)
        try
            msg = fn();
            res(end + 1) = struct('name', name, 'ok', true, 'msg', msg);
        catch ME
            res(end + 1) = struct('name', name, 'ok', false, 'msg', ME.message);
        end
        fprintf('%-5s %-34s %s\n', ternary(res(end).ok, 'PASS', 'FAIL'), name, res(end).msg);
    end

[~, host] = system('hostname');
fprintf('\nmatlab_node_check on %s, MATLAB %s\n\n', strtrim(host), version);
check('1 license', @() strjoin(arrayfun(@(l) l.feature, license('inuse'), 'UniformOutput', false), ', '));
check('2 NetCDF read/write', @() nc_check(outdir));
f = [];
check('3 invisible figure -> PNG', @() fig_check());
check('4 getframe (invisible)', @() frame_check());
check('5 VideoWriter Motion JPEG AVI', @() video_check('Motion JPEG AVI', 'avi'));
check('6 VideoWriter MPEG-4', @() video_check('MPEG-4', 'mp4'));
if ~isempty(f) && isvalid(f), close(f); end

ok = all([res(1:5).ok]);
fprintf('\n%s: checks 1-5 %s (6 is optional: run_vishoals.sh converts the AVI)\n', ...
        ternary(ok, 'OK', 'NOT OK'), ternary(ok, 'all pass', 'failed'));

    function msg = nc_check(d)
        fn = fullfile(d, 'mnc_check.nc');
        if isfile(fn), delete(fn); end
        nccreate(fn, 'a', 'Dimensions', {'x', 3});
        ncwrite(fn, 'a', [1 2 3]);
        a = ncread(fn, 'a');
        assert(isequal(a(:)', [1 2 3]), 'read back %s', mat2str(a));
        delete(fn);
        msg = 'wrote and read back a variable';
    end

    function msg = fig_check()
        f = figure('Visible', 'off', 'Position', [0 0 640 480], 'Color', 'w');
        tl = tiledlayout(f, 1, 2);
        ax = nexttile(tl); pcolor(ax, peaks(50)); shading(ax, 'flat'); colorbar(ax);
        ax = nexttile(tl); plot(ax, 1:10, (1:10).^2, 'LineWidth', 2); title(ax, 'check \epsilon_k');
        png = fullfile(outdir, 'mnc_check.png');
        exportgraphics(f, png, 'Resolution', 100);
        d = dir(png);
        msg = sprintf('%s, %.0f kB, renderer %s', png, d.bytes / 1e3, rendererinfo(ax).GraphicsRenderer);
        delete(png);
    end

    function msg = frame_check()
        fr = getframe(f);
        msg = sprintf('%d x %d frame', size(fr.cdata, 2), size(fr.cdata, 1));
    end

    function msg = video_check(profile, ext)
        fn = fullfile(outdir, ['mnc_check.' ext]);
        v = VideoWriter(fn, profile);
        v.FrameRate = 5;
        open(v);
        for k = 1:5
            title(gca(f), sprintf('frame %d', k));
            writeVideo(v, getframe(f));
        end
        close(v);
        d = dir(fn);
        msg = sprintf('5 frames, %.0f kB', d.bytes / 1e3);
        delete(fn);
    end
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
