# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

This is an academic ML project (Universidad de Costa Rica, course IE0435, Proyecto 1) that detects contamination (rice grains) on a simulated white production-line surface using classical machine learning — not deep learning. Images are converted to binary pixel vectors and fed to classical scikit-learn classifiers (KNN, SVM, Decision Tree, Naive Bayes); the best-performing model is exported with `joblib`.

There is no application code, API, or test suite — the repository is a linear data/ML pipeline of three standalone scripts plus the data artifacts they produce.

## Pipeline and commands

Install dependencies (note: `requirements.txt` is currently empty; install manually):

```bash
python -m pip install opencv-python numpy pandas scikit-learn joblib
```

The pipeline runs in three sequential stages. Each script is standalone (no CLI args, no config) and writes its output to fixed filenames in the repo root.

1. **`crear_dataset.py`** — builds the individual dataset.
   - Reads images from `dataset/positivas/` (label 1) and `dataset/negativas/` (label 0).
   - Preprocesses each image: grayscale → resize to 128×128 → binary threshold (127) → flatten to a 16384-length vector, with label appended as the last column.
   - Also writes intermediate grayscale/binary visualizations to `procesadas/grises/` and `procesadas/binarias/` (created on demand, not checked in).
   - Outputs `dataset.csv` (one row per image, 16385 columns: 16384 pixel features + label).
   - Run: `python crear_dataset.py`

2. **`unir_datasets.py`** — merges per-student datasets into the group dataset.
   - Reads all `*.csv` files from a local `datasets_grupo/` directory (not present in this repo — must be populated manually with classmates' exported `dataset.csv` files before running).
   - Normalizes column count: if a CSV has 16386 columns (stray index column), drops the first column; otherwise requires exactly 16385 columns or the file is skipped.
   - Concatenates all valid CSVs and writes `dataset_grupo.csv`.
   - Run: `python unir_datasets.py`

3. **`entrenar_modelos.py`** — trains and evaluates classical models, exports the final one.
   - Loads `dataset_grupo.csv` (last column = label, rest = pixel features).
   - Trains/evaluates 4 models on a single stratified 80/20 split: `KNeighborsClassifier(n_neighbors=3)`, `SVC(kernel="linear")`, `DecisionTreeClassifier(max_depth=5, random_state=42)`, `GaussianNB()`. Prints accuracy/precision/recall/F1/confusion matrix/classification report for each.
   - Re-evaluates all 4 models across 10 different `random_state` splits (`[0,1,2,3,4,5,10,20,42,100]`) and picks the model with the highest **average** accuracy across splits (currently Naive Bayes, ~0.8708 average accuracy per README).
   - Refits the winning model on the **entire** `dataset_grupo.csv` (no held-out data) and dumps it via `joblib` to `modelo_final.joblib`.
   - Run: `python entrenar_modelos.py`

There are no build steps, linters, or automated tests configured in this repo.

## Key conventions / gotchas

- **Image → feature encoding**: 128×128 grayscale image, binarized with threshold 127 (`1` = white background/no object, `0` = object present), flattened row-major into a 16384-dim feature vector. Any new preprocessing code must match this exact encoding to stay compatible with `dataset_grupo.csv`.
- **Dataset schema**: both `dataset.csv` and `dataset_grupo.csv` have 16385 unlabeled numeric columns (16384 pixel features + 1 label column, label is last). `unir_datasets.py` forces integer column names `0..16384` on every merged CSV to guarantee alignment before concatenation.
- **Final model filename mismatch**: `entrenar_modelos.py` always writes `modelo_final.joblib`, but the checked-in exported model in the repo root is named `C05859_LuisEnrique_Pereira.joblib` (renamed manually per the student's submission ID) — the README also references a lowercase-first-letter variant (`c05859_...joblib`). If you regenerate the model, check whether it needs to be renamed to match what the README/grading expects.
- **`MODEL_CARD.md` and `requirements.txt` are currently empty placeholders** — fill in accordingly rather than assuming they document anything today.
- Scripts use `print()`-based logging throughout (in Spanish) instead of the `logging` module — follow this style if extending them for consistency.
- All prose in `README.md` and `DATASET.md` is written in Spanish; keep documentation additions consistent with that language unless told otherwise.
