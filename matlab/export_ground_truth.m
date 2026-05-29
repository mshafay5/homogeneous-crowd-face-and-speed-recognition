function export_ground_truth(matPath, labelName, outputPath)
%EXPORT_GROUND_TRUTH Export MATLAB Image Labeler boxes to a text file.
%
% The output format is:
%   frame_001.jpg<TAB>x,y,w,h
%
% Example:
%   export_ground_truth("annotations/Ibrar_GT.mat", "Ibrar_Face", ...
%       "data/sample_dataset/subject_3/ground_truth.txt")

arguments
    matPath (1, 1) string
    labelName (1, 1) string
    outputPath (1, 1) string
end

if ~isfile(matPath)
    error("Ground-truth MAT file does not exist: %s", matPath);
end

data = load(matPath);
variableNames = fieldnames(data);

if isfield(data, "gTruth")
    gTruth = data.gTruth;
elseif isfield(data, "g")
    gTruth = data.g;
else
    gTruth = data.(variableNames{1});
end

if ~isfield(gTruth.LabelData, labelName)
    error("Label '%s' was not found in the MAT file.", labelName);
end

boxes = gTruth.LabelData.(labelName);
sources = gTruth.DataSource.Source;

outputFolder = fileparts(outputPath);
if outputFolder ~= "" && ~isfolder(outputFolder)
    mkdir(outputFolder);
end

fid = fopen(outputPath, "w");
cleanup = onCleanup(@() fclose(fid));

for i = 1:numel(boxes)
    box = boxes{i};
    if isempty(box)
        continue;
    end
    [~, frameName, extension] = fileparts(sources{i});
    fprintf(fid, "%s%s\t%d,%d,%d,%d\n", frameName, extension, box(1), box(2), box(3), box(4));
end

fprintf("Saved ground truth to %s\n", outputPath);
end
