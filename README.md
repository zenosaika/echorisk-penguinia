# Penguinia at EchoRisk-MICCAI 2026

Code for our entry to the [EchoRisk-MICCAI 2026](https://echorisk-miccai.github.io/)
challenge. It placed 3rd in Task 1 (LVEF estimation) with a hidden-test MAE of 4.598.

P. Phenhiran, A. Samansee, C. Palawan, S. Suntudkan. Orthogonalising LVEF: Cyclic
Consistency and Expert Cavity Supervision. MICCAI 2026 Satellite Events, LNCS 17268.
https://doi.org/10.1007/978-3-032-43983-3_4

## Contents

- `submission/`: the inference containers we submitted for Tasks 1, 2 and 3.
- `weights/download_weights.py`: fetches every weight file the containers need.
- `training/`: training code for the four Task 1 models, plus data preparation and the blend fit.

Our weights are on Hugging Face at
[Phuree/echorisk-penguinia-weights](https://huggingface.co/Phuree/echorisk-penguinia-weights),
and our 369 manual LV-cavity outlines at
[Phuree/echorisk-lv-cavity-polygons](https://huggingface.co/datasets/Phuree/echorisk-lv-cavity-polygons).

All models start from [EchoNet-Dynamic](https://github.com/echonet/dynamic)
(Ouyang et al., Nature 2020): its R(2+1)D-18 LVEF model, and its DeepLabV3 LV
segmentation model for pseudo-labels and Task 2. We do not redistribute these
weights. The download script takes them from the
[official release](https://github.com/douyang/EchoNetDynamic/releases/tag/v1.0.0).

The challenge data (CARDIOCARE cohort) are not included. Access is granted by the
challenge organisers.

## Method

Task 1 averages four R(2+1)D-18 models that differ in their auxiliary loss:

- Cons: the prediction on a clip is pulled towards the prediction on a temporally
  rolled copy, and the pooling attention is trained towards the LV cavity.
- Cavity: a decoder segments the LV cavity, trained on pseudo-labels and our manual masks.
- Hybrid: both losses.
- A2C-Only: as Hybrid, but the LVEF output sees only the A2C view.

The blend weights are 0.33, 0.24, 0.12 and 0.31. On validation the blend has an
MAE of 3.90, against 4.17 to 4.61 for the single models.

Task 2 combines a classifier on beat-anchored A4C clips with the Task 1 LVEF.
Task 3 feeds two LVEF predictions of the unmodified EchoNet-Dynamic model to a
logistic regression.

## Running inference

```bash
python weights/download_weights.py --task 1
cd submission
docker buildx build --platform=linux/amd64 -t echorisk:task1 --load -f task1/Dockerfile .
docker run --rm --gpus '"device=0"' --network none --memory 40g --shm-size 512m \
    -v /path/to/input:/input:ro -v /path/to/output:/output echorisk:task1
```

The input format and the other two tasks are described in
[submission/README.md](submission/README.md).

## Limitations

- Checkpoint epochs, the choice of models and the blend weights were all selected
  on the 156-exam validation split, so the validation MAE of 3.90 is optimistic.
  The hidden-test MAE was 4.598.
- Predictions are pulled towards the mean. The 4 validation exams with LVEF below
  50% had an MAE of 15.4.
- Exams without an A2C view are less accurate (validation MAE 4.97 against 3.82).
- Research code. Not for clinical use.

## Licence

The code is MIT licensed. The weights and polygons are released under CC BY-NC-SA 4.0,
the licence of the challenge data they come from.

## Citation

```bibtex
@inproceedings{phenhiran2026orthogonalising,
  title     = {Orthogonalising {LVEF}: Cyclic Consistency and Expert Cavity Supervision},
  author    = {Phenhiran, Phuree and Samansee, Askas and Palawan, Chamil and Suntudkan, Supakorn},
  booktitle = {MICCAI 2026 Satellite Events},
  series    = {Lecture Notes in Computer Science},
  volume    = {17268},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-43983-3_4}
}
```

If you use the models, please also cite EchoNet-Dynamic (Ouyang et al., Nature 580,
252-256, 2020) and the EchoRisk dataset (Kalliatakis et al., arXiv:2607.01039, 2026).
