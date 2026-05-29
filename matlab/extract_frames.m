function extract_frames(videoPath, outputDir)
%EXTRACT_FRAMES Save all frames from a video as JPEG images.
%
% Example:
%   extract_frames("videos/input.mp4", "data/sample_dataset/subject_1/frames")

arguments
    videoPath (1, 1) string
    outputDir (1, 1) string
end

if ~isfile(videoPath)
    error("Input video does not exist: %s", videoPath);
end

if ~isfolder(outputDir)
    mkdir(outputDir);
end

video = VideoReader(videoPath);
frameIndex = 1;

while hasFrame(video)
    frame = readFrame(video);
    imageName = sprintf("frame_%d.jpg", frameIndex);
    imwrite(frame, fullfile(outputDir, imageName));
    frameIndex = frameIndex + 1;
end

fprintf("Saved %d frames to %s\n", frameIndex - 1, outputDir);
end
