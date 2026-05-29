# Data

`sample_dataset/` contains a small subset for testing the repository scripts.

Each subject folder contains:

- `reference_faces/`: target-person reference images.
- `frames/`: sample crowd frames.
- `frames_selected/`: a smaller selected frame set for quick experiments.
- `ground_truth.txt`: frame-level target bounding boxes in `frame_name<TAB>x,y,w,h` format.

Use the same layout for your own videos or larger datasets.
