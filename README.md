# House Recognition

Binary image classification pipeline for predicting whether an image contains a house.

## Task

- Input: street-view style images
- Output: `1` (Yes — contains a house) / `0` (No)
- Submission format: `id,answer`

## What Is Included

- `House_Recognition.ipynb` — full self-contained pipeline (training, inference, submission)

## What Is Not Included

The repository is intended to be pushed **without dataset files**. These are expected to stay local and are ignored by git:

- `train/train/`
- `test/test/`
- `train.csv`
- `sample_submission.csv`
- `artifacts/` — checkpoints, cached weights, and probability files

## Expected Local Folder Layout

```text
House Recognition/
├── House_Recognition.ipynb
├── train.csv
├── sample_submission.csv
├── train/
│   └── train/
│       └── *.jpg
└── test/
    └── test/
        └── *.jpg
```

## Pipeline Summary

The notebook runs a two-stage pipeline:

**Stage 1 — Teacher Ensemble**
- 4-fold stratified cross-validation
- `efficientnet_b0` + `convnext_tiny` (both pretrained)
- Test-time augmentation (horizontal flip)
- Out-of-fold threshold search

**Stage 2 — Student Refinement**
- `efficientnet_v2_s` (pretrained)
- Soft pseudo-labeling from teacher predictions on test images
- Conservative blend (75% teacher / 25% student)
- Aggressive blend (60% teacher / 40% student)

## Output Files

Running the notebook generates:

| File | Description |
|------|-------------|
| `Submission.csv` | Default submission (conservative blend) |
| `Submission_teacher_ensemble.csv` | Teacher-only predictions |
| `Submission_teacher_student_conservative.csv` | Safer teacher + student blend |
| `Submission_teacher_student_aggressive.csv` | Stronger alternate candidate |
| `artifacts/` | Fold checkpoints, OOF & test probabilities, CV summary |

## Environment

```
Python 3.11
PyTorch 2.9
torchvision 0.24
CUDA-enabled GPU (recommended; CPU also supported but slow)
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

Open `House_Recognition.ipynb` and run all cells from top to bottom.

## Notes on Submission Strategy

- **Most conservative**: use `Submission_teacher_ensemble.csv` — lower variance, safer for private leaderboard.
- **Default**: `Submission.csv` uses the conservative blend (75/25) — a good balance.
- **Aggressive**: use `Submission_teacher_student_aggressive.csv` only if the conservative version underperforms on public score.

## Repository Tips

Before pushing to GitHub:

- Do not commit dataset files (`train/`, `test/`, `*.csv`)
- Do not commit `artifacts/`
- Do not commit generated submission CSVs unless intentional

## License

Add a license if you plan to share this project publicly.
