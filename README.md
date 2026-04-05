# House Recognition

Binary image classification pipeline for predicting whether an image contains a house.

This project was built for a competition-style workflow where the dataset is provided separately and the repository only stores code, notebooks, and documentation.

## Task

- Input: street-view style images
- Output:
  - `Yes` -> `1`
  - `No` -> `0`
- Submission format: `id,answer`

## What Is Included

- [House_Recognition.ipynb](./House_Recognition.ipynb)
  - Notebook entrypoint that runs the full training/inference pipeline
- [train_house_ensemble.py](./train_house_ensemble.py)
  - Main training script used for the stronger leaderboard-oriented pipeline

## What Is Not Included

The repository is intended to be pushed **without dataset files**. That means these are expected to stay local and are ignored by git:

- `train/train/`
- `test/test/`
- `train.csv`
- `sample_submission.csv`
- generated checkpoints and cache files under `artifacts/`

## Expected Local Folder Layout

Place the dataset locally in this structure before running the notebook or script:

```text
House Recognition/
|-- House_Recognition.ipynb
|-- train_house_ensemble.py
|-- train.csv
|-- sample_submission.csv
|-- train/
|   `-- train/
|       `-- *.jpg
`-- test/
    `-- test/
        `-- *.jpg
```

## Pipeline Summary

The current stronger pipeline is built in two stages:

1. Teacher ensemble
   - 4-fold cross-validation
   - pretrained `efficientnet_b0`
   - pretrained `convnext_tiny`
   - test-time augmentation with horizontal flip
   - out-of-fold threshold search

2. Student refinement
   - pretrained `efficientnet_v2_s`
   - soft pseudo-labeling from teacher predictions on test images
   - conservative and aggressive blend variants

## Output Files

Running the pipeline will generate:

- `Submission.csv`
  - default submission file
- `Submission_teacher_ensemble.csv`
  - teacher-only version
- `Submission_teacher_student_conservative.csv`
  - safer blend of teacher + student
- `Submission_teacher_student_aggressive.csv`
  - stronger blend if you want an alternate candidate
- `artifacts/`
  - fold checkpoints
  - cached pretrained weights
  - OOF probabilities
  - test probabilities

## Recommended Submission Order

If you want to try multiple candidates on the leaderboard, this is a reasonable order:

1. `Submission.csv`
2. `Submission_teacher_ensemble.csv`
3. `Submission_teacher_student_aggressive.csv`

## Environment

Tested locally with:

- Python 3.11
- PyTorch 2.9
- torchvision 0.24
- CUDA-enabled GPU

The script also supports CPU execution, but training will be much slower.

## Installation

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Run

### Option 1: Notebook

Open [House_Recognition.ipynb](./House_Recognition.ipynb) and run all cells.

### Option 2: Script

```bash
python train_house_ensemble.py
```

## Notes On Public vs Private Score

- The teacher-only pipeline is more conservative and typically safer for private leaderboard stability.
- The student pseudo-label stage is not memorizing hidden answers, but it is more transductive and can be a bit riskier for private leaderboard generalization.
- If you want the most conservative version, use `Submission_teacher_ensemble.csv`.

## Repository Tips

Before pushing to GitHub:

- keep the dataset in your local folders only
- do not commit `artifacts/`
- do not commit generated submission CSVs unless you explicitly want them in the repo

## License

Add a license if you plan to share this project publicly.
