# Homogeneous Crowd Face and Speed Recognition

This repository contains a compact project implementation for recognizing a target person in a homogeneous crowd and estimating the target person's walking speed from video-frame bounding boxes. The project uses MTCNN for face detection and DeepFace embeddings for target-person recognition through reference-image voting. A small subset dataset is included so the code structure can be tested without the original full video collection.

The original project was developed for the computer vision project **Facial Recognition in a Homogeneous Crowd using Deep Learning**. This GitHub version focuses on reproducible code, clear dataset layout, and reusable scripts for face recognition and speed estimation.

## Quick Links

- [Sample dataset](data/sample_dataset)
- [Face recognition script](scripts/run_face_recognition.py)
- [Speed recognition script](scripts/run_speed_recognition.py)
- [MATLAB frame extraction utility](matlab/extract_frames.m)
- [MATLAB ground-truth export utility](matlab/export_ground_truth.m)
- [LaTeX report source](docs/latex_source)

## Method Overview

The pipeline has four stages:

1. Extract frames from a video.
2. Detect faces in each frame using MTCNN.
3. Compare detected faces against target-person reference images using DeepFace embeddings and cosine similarity.
4. Select the target face by majority voting across reference images, then estimate speed from the motion of the selected bounding box.

![Framework](figures/framework.png)

## Voting Strategy

For each crowd frame, the script detects all visible faces. Each reference image of the target person votes for the detected face with the highest cosine similarity. The detected face with the most votes is selected as the target face for that frame.

![Voting strategy](figures/voting.png)

## Example Model Output

The original project used bounding boxes to visualize recognized and misclassified faces in the homogeneous-crowd setting.

![Model output](figures/modelOut.png)

## Table 1: Recognition Results from the Original Project

The table below is reproduced from the project report. Values are recognition rates in percent.

| Face recognition model | Embedding size | Test Subject 1 (S) | Test Subject 2 (G) | Test Subject 3 (I) |
| --- | ---: | ---: | ---: | ---: |
| S-Face | 128 | 96.5 | 17 | 56 |
| FaceNet512 | 512 | 96.5 | 45 | 62.5 |
| VGG-Face | 2622 | 87.5 | 14 | 26.5 |
| DeepFace | 4096 | 10.5 | 11 | 27 |

A machine-readable copy is available at [`tables/table1_model_results.csv`](tables/table1_model_results.csv).

## Speed Calculation

Speed is estimated from the displacement of the selected target-face bounding box across video frames. The method uses the middle-frame face height to convert pixels to centimeters:

```text
centimeters_per_pixel = average_face_length_cm / middle_bounding_box_height_pixels
elapsed_time_seconds = delta_frames / fps
distance_meters = pixel_displacement * centimeters_per_pixel / 100
speed_meters_per_second = distance_meters / elapsed_time_seconds
speed_kilometers_per_hour = speed_meters_per_second * 3.6
```

The default average face length is `21.4 cm`, matching the original project calculation `2.4 + 11.5 + 7.5`. This is an approximation and should be replaced by a scene-specific calibration object for more reliable speed estimation.

## Repository Structure

```text
.
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- .gitignore
|-- data/
|   `-- sample_dataset/
|       |-- subject_1/
|       |-- subject_2/
|       `-- subject_3/
|-- docs/
|   `-- latex_source/
|-- figures/
|   |-- framework.png
|   |-- voting.png
|   `-- modelOut.png
|-- matlab/
|   |-- extract_frames.m
|   `-- export_ground_truth.m
|-- scripts/
|   |-- recognition_utils.py
|   |-- run_face_recognition.py
|   `-- run_speed_recognition.py
|-- tables/
|   `-- table1_model_results.csv
`-- results/
```

## Installation

Create a Python environment and install the project dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

DeepFace and MTCNN may install TensorFlow-backed dependencies. A GPU is optional; CPU execution works for small tests but can be slow.

## Dataset Layout

The included subset follows this structure:

```text
data/sample_dataset/
  subject_1/
    reference_faces/
    frames/
    frames_selected/
    ground_truth.txt
  subject_2/
    reference_faces/
    frames/
    frames_selected/
    ground_truth.txt
  subject_3/
    reference_faces/
    frames/
    frames_selected/
    ground_truth.txt
```

`reference_faces/` contains known target-person images. `frames/` and `frames_selected/` contain crowd frames. `ground_truth.txt` stores target bounding boxes as:

```text
frame_name.jpg    x,y,w,h
```

## Run Face Recognition

Run recognition on the included selected frames for subject 1:

```bash
python scripts/run_face_recognition.py ^
  --frames data/sample_dataset/subject_1/frames_selected ^
  --references data/sample_dataset/subject_1/reference_faces ^
  --ground-truth data/sample_dataset/subject_1/ground_truth.txt ^
  --model Facenet512 ^
  --draw-boxes ^
  --output-dir results/subject_1_face_recognition
```

Run the same pipeline for subject 2 or subject 3 by changing the subject folder.

## Run Speed Recognition

Speed recognition first recognizes the target face in the selected frames, then estimates speed from the first, middle, and last recognized frames:

```bash
python scripts/run_speed_recognition.py ^
  --frames data/sample_dataset/subject_1/frames_selected ^
  --references data/sample_dataset/subject_1/reference_faces ^
  --ground-truth data/sample_dataset/subject_1/ground_truth.txt ^
  --model Facenet512 ^
  --fps 30 ^
  --average-face-length-cm 21.4 ^
  --draw-boxes ^
  --output-dir results/subject_1_speed_recognition
```

You can also specify exact speed frames:

```bash
python scripts/run_speed_recognition.py ^
  --frames data/sample_dataset/subject_1/frames_selected ^
  --references data/sample_dataset/subject_1/reference_faces ^
  --first-frame frame_183.jpg ^
  --middle-frame frame_510.jpg ^
  --last-frame frame_731.jpg
```

Outputs include:

- Recognition CSV files.
- Speed summary JSON files.
- Optional annotated frames with predicted target bounding boxes.

## MATLAB Utilities

Extract frames from a video:

```matlab
extract_frames("videos/input.mp4", "data/sample_dataset/subject_1/frames")
```

Export MATLAB Image Labeler bounding boxes to the project text format:

```matlab
export_ground_truth("annotations/Ibrar_GT.mat", "Ibrar_Face", "data/sample_dataset/subject_3/ground_truth.txt")
```

## Notes and Limitations

- The included dataset is a small subset for demonstration and code testing.
- Recognition quality depends on face size, occlusion, pose, image quality, and similarity between people in the crowd.
- Speed estimation from face bounding boxes is approximate and should be treated as a proof-of-concept unless calibrated with scene geometry.
- The scripts do not download external datasets or pretrained model files manually; DeepFace downloads supported model weights as needed.

## Citation / Reference

If this repository helps your project, please cite or link to this GitHub repository:

```bibtex
@misc{ShafayHomogeneousCrowdFaceSpeedRecognition,
  title = {Homogeneous Crowd Face and Speed Recognition},
  author = {Shafay, Muhammad and Amin, Ibrar and Garibeh, Mohammad Hamdan},
  year = {2026},
  howpublished = {\url{https://github.com/mshafay5/homogeneous-crowd-face-and-speed-recognition}}
}
```

## License

The code in this repository is released under the MIT License. See [`LICENSE`](LICENSE).

The included sample images are provided only as a small project demonstration subset.
