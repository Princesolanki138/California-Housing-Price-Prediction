# California Housing Price Prediction

A machine learning project that predicts median house values in California districts using
the classic California Housing dataset. It trains a Random Forest regressor inside a
scikit-learn preprocessing pipeline and uses the saved model to run batch inference on new data.

## Overview

The project has two scripts:

- **`main.py`** — the production script. It trains a model the first time it runs and saves it.
  On every subsequent run it loads the saved model and performs inference on `input.csv`.
- **`main_notes.py`** — an exploratory script used to compare Linear Regression, Decision Tree,
  and Random Forest models via 10-fold cross-validation. Useful for understanding how the final
  model was chosen.

## How it works

`main.py` follows a train-once / infer-many pattern controlled by the presence of `model.pkl`:

1. **Training phase** (runs when `model.pkl` does not exist):
   - Loads `housing.csv`.
   - Creates an income category and performs a **stratified train/test split** so the training
     sample is representative across income levels.
   - Builds a preprocessing pipeline:
     - Numerical features → median imputation + standard scaling.
     - Categorical feature (`ocean_proximity`) → one-hot encoding.
   - Trains a `RandomForestRegressor` (300 trees, `max_depth=20`).
   - Saves the trained model to `model.pkl` and the pipeline to `pipeline.pkl`.

2. **Inference phase** (runs when `model.pkl` exists):
   - Loads the saved model and pipeline.
   - Reads `input.csv`, transforms it through the pipeline, and predicts `median_house_value`.
   - Writes the results to `output.csv`.

## Requirements

- Python 3.8+
- Dependencies:

```bash
pip install pandas numpy scikit-learn joblib
```

## Usage

**First run — trains and saves the model:**

```bash
python main.py
```

**Subsequent runs — predicts on `input.csv` and writes `output.csv`:**

```bash
python main.py
```

To retrain from scratch, delete `model.pkl` and `pipeline.pkl` and run `main.py` again.

**Model comparison / exploration:**

```bash
python main_notes.py
```

## Files

| File             | Description                                             |
| ---------------- | ------------------------------------------------------- |
| `main.py`        | Train + inference script                                |
| `main_notes.py`  | Model comparison and cross-validation experiments       |
| `housing.csv`    | Training dataset (California housing data)               |
| `input.csv`      | Input rows to run predictions on                         |
| `output.csv`     | Generated predictions (created by inference phase)       |
| `model.pkl`      | Saved trained Random Forest model (generated)            |
| `pipeline.pkl`   | Saved preprocessing pipeline (generated)                 |

## Dataset

The dataset contains California district-level features such as location, median income,
housing age, total rooms, population, and proximity to the ocean. The target is the
district's median house value.
