# Scripts

## Face recognition

```bash
python scripts/run_face_recognition.py ^
  --frames data/sample_dataset/subject_1/frames_selected ^
  --references data/sample_dataset/subject_1/reference_faces ^
  --ground-truth data/sample_dataset/subject_1/ground_truth.txt ^
  --model Facenet512 ^
  --draw-boxes
```

## Speed recognition

```bash
python scripts/run_speed_recognition.py ^
  --frames data/sample_dataset/subject_1/frames_selected ^
  --references data/sample_dataset/subject_1/reference_faces ^
  --ground-truth data/sample_dataset/subject_1/ground_truth.txt ^
  --model Facenet512 ^
  --fps 30 ^
  --average-face-length-cm 21.4 ^
  --draw-boxes
```

Both scripts write outputs to `results/` by default.
