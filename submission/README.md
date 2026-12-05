# Submission containers

The containers we submitted for the hidden-test evaluation, one per task. Each reads
`/input/manifest.csv` and `/input/videos/` and writes `/output/predictions.csv`.
They run without network access, so the weights are copied into the image at build time.

| Task | Output column | Validation, measured in the container | Hidden test |
|---|---|---|---|
| 1 LVEF | `lvef_pred` | MAE 3.90 | MAE 4.598 (3rd) |
| 2 LV dysfunction | `dysfunction_pred` | AUROC 0.783 | AUROC 0.795 |
| 3 CTRCD | `cardiotoxicity_pred` | AUROC 0.711 to 0.716, depending on GPU | - |

## Build and run

From the repository root, download the weights into `submission/task*/checkpoints/`:

```bash
python weights/download_weights.py            # or --task 1
```

Then build from this folder, so that `shared/` is in the build context:

```bash
docker buildx build --platform=linux/amd64 -t echorisk:task1 --load -f task1/Dockerfile .
docker run --rm --gpus '"device=0"' --network none --memory 40g --shm-size 512m \
    -v /path/to/input:/input:ro -v /path/to/output:/output echorisk:task1
```

Replace `task1` with `task2` or `task3` for the other tasks.

`manifest.csv` has the columns `patient_id, timepoint, video_a4c, video_a2c`, with
paths relative to `/input/videos/`. An empty cell means the view is missing; it is
then fed as a zero clip with a presence flag of 0.

Before inference starts, each container writes a constant prediction for every row
(LVEF 60, dysfunction 0.15, CTRCD 0.5), so a crash still leaves a complete file.
On one A40, Task 1 took about 6 minutes for 337 exams and used 2 GB of GPU memory.

## Preprocessing

One clip per view: 32 frames at stride 2 from the centre of the cine, with the area
outside the ultrasound sector set to zero, cropped and scaled to 112 x 112, grayscale
copied to 3 channels.

## Task 1

`lvef = 0.33 Cons + 0.24 Cavity + 0.12 Hybrid + 0.31 A2C-Only`, clipped to [5, 90].

Cons is a `SegGatedDual` model; the other three are `DualViewMultiTask` models
(`shared/backbone.py`). The A2C-Only model predicts 60 when the A2C view is missing.

## Task 2

`p = 0.55 * mean(EN-BA seeds 0, 1, 2) + 0.45 * sigmoid(-z)`, where `z` is the
Task 1 LVEF standardised over the input exams. EN-BA is an R(2+1)D-18 classifier
on the A4C clip, rolled so that it starts at the first end-diastole. End-diastole is
found as the first peak of the LV-cavity area segmented by the EchoNet-Dynamic
DeepLabV3 model.

## Task 3

The unmodified EchoNet-Dynamic LVEF model predicts each view at five temporal rolls
(-8, -4, 0, 4, 8 frames). The mean over rolls on A4C and the minimum over rolls on
A2C go into a class-balanced logistic regression (C = 1e-4) fitted on the Task 3
training split. The strong regularisation keeps the outputs close to 0.5; only
their ranking matters for AUROC. `lr.pkl` was saved with scikit-learn 1.9.
