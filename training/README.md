# Training (Task 1)

These scripts trained the four released Task 1 models. They have been cleaned up
since, and we checked on synthetic data that they give the same results as the
original scripts. We have not retrained the models from scratch with them.

Training needs the challenge DICOMs, which we cannot share, and one CUDA GPU. The
whole clip cache (about 3 GB) is kept in GPU memory.

## Setup

```bash
pip install torch torchvision numpy scipy pandas pydicom opencv-python-headless
python weights/download_weights.py --echonet-only --dest weights/echonet
export ECHORISK_DATA_ROOT=/path/to/challenge/data    # contains Task1/public/...
```

Other paths can be set with `ECHORISK_CACHE_DIR`, `ECHONET_WEIGHTS` and
`ECHONET_SEG_WEIGHTS` (see `common/paths.py`).

## Data

```bash
python training/data/build_clip_cache.py --split train
python training/data/build_clip_cache.py --split val
python training/data/pseudo_label_deeplab.py --out outputs/deeplab_pseudo_labels
python training/data/rasterize_polygons.py \
    --polygons lv_cavity_polygons_train.jsonl --out outputs/manual_masks/all.npz
```

`build_clip_cache.py` decodes one 32-frame clip per view. `pseudo_label_deeplab.py`
segments every A4C frame with the EchoNet-Dynamic DeepLabV3 model and keeps the
largest (ED) and smallest (ES) cavity; a clip is used only if the largest area is at
least 300 pixels and at least 1.2 times the smallest. `rasterize_polygons.py` turns
our polygons (from the Hugging Face dataset) into masks aligned with the clips.
Where an exam has a manual mask, it replaces the pseudo-label.

## Models

```bash
M="--auto-labels outputs/deeplab_pseudo_labels/train.npz --manual-masks outputs/manual_masks/all.npz"
python training/t1/train_cons.py --out out/cons $M
python training/t1/train_seg_aux.py --arm cavity --out out/cavity $M
python training/t1/train_seg_aux.py --arm hybrid --out out/hybrid $M
python training/t1/train_seg_aux.py --arm a2c_only --out out/a2c_only $M
```

| Arm | Batch | Losses | Released val MAE |
|---|---|---|---|
| Cons | 4 | MSE + 0.2 gate BCE (A4C) + 0.05 consistency, fp32, no augmentation | 4.173 |
| Cavity | 16 | MSE + 0.5 Dice-BCE (A4C and A2C) | 4.327 |
| Hybrid | 8 | MSE + 0.5 Dice-BCE + 0.05 consistency | 4.610 |
| A2C-Only | 8 | as Hybrid, A4C hidden from the LVEF output | 4.370 |

All arms train for 35 epochs with AdamW (learning rate 1e-4 for the backbone and
5e-4 for new layers, weight decay 1e-4), gradient clipping at 1.0 and seed 0, and
keep the epoch with the lowest validation MAE. Cavity, Hybrid and A2C-Only use bf16
autocast, 3 warm-up epochs then cosine decay, and augmentation (contrast, brightness,
horizontal flip, rotation, translation, temporal roll). The augmentation is applied
to the clips but not to the cavity targets. Cons uses cosine decay without warm-up.

Differences from the released runs:

- The released Cons and Cavity models were trained with an earlier set of 245
  manual masks; Hybrid and A2C-Only used all 369.
- The batch size of the released Hybrid and A2C-Only runs was not logged. 8 is the
  default of the script they were trained with.

## Blend

```bash
python training/t1/fit_blend.py \
    --arm Cons=out/cons/val_preds_seed0.npz --arm Cavity=out/cavity/val_predictions.npz \
    --arm Hybrid=out/hybrid/val_predictions.npz --arm A2C-Only=out/a2c_only/val_predictions.npz
```

The weights are fitted by minimising MAE on the simplex in each leave-one-out fold
of the validation set and then averaged. On our predictions this gives 0.33, 0.24,
0.12 and 0.31, with a validation MAE of 3.90 and a leave-one-out MAE of 3.94. Since
the validation set also selected the checkpoints, the 3.90 is optimistic; for new
work, select on folds of the training set instead.

## Not included

Training code for Task 2 (EN-BA) and the Task 3 logistic regression fit. The Task 3
settings are stored in `lr.pkl` (C = 1e-4, class-balanced, lbfgs, random_state 42).
