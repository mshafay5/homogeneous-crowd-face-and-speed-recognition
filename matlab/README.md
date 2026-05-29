# MATLAB Utilities

`extract_frames.m` converts a video file into numbered JPEG frames.

```matlab
extract_frames("videos/input.mp4", "data/sample_dataset/subject_1/frames")
```

`export_ground_truth.m` converts MATLAB Image Labeler output into the tab-delimited text format used by the Python scripts.

```matlab
export_ground_truth("annotations/Ibrar_GT.mat", "Ibrar_Face", "data/sample_dataset/subject_3/ground_truth.txt")
```
