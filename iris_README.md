# Iris Species Classification

Classifies iris flowers into species (setosa, versicolor, virginica) using sepal/petal
length & width. Compares k-NN, Logistic Regression, and Decision Tree classifiers.

## Dataset

Uses the classic Iris dataset, built directly into scikit-learn (`sklearn.datasets.load_iris`)
— no download needed. This is the same dataset referenced at
[Kaggle: Iris Classification Dataset](https://www.kaggle.com/datasets/bhanupratapbiswas/iris-classification-dataset).

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

To pin the exact versions used to build this notebook:
```bash
pip freeze > requirements.txt
```

## Running the Notebook

```bash
jupyter notebook iris_classification.ipynb
```

Run all cells top to bottom (`Cell` → `Run All`). No dataset file is required — the data
loads directly from scikit-learn.

## What the Notebook Does

1. **Loads** the Iris dataset (150 samples, 3 balanced classes, no missing values).
2. **EDA**: pairplot, scatter plots (petal & sepal dimensions), boxplots by species,
   and histograms — showing petal length/width separate the species especially well.
3. **Trains & compares**:
   - k-Nearest Neighbors (k=5)
   - Logistic Regression
   - Decision Tree (max depth 4)
4. **Evaluates** with accuracy, macro precision/recall/F1, per-class classification
   reports, confusion matrices, and 5-fold cross-validation.
5. **Saves** the best-performing model (by macro F1):
   - `iris_model.pkl`
   - `iris_scaler.pkl`
   - `iris_target_names.pkl`
6. **Inference example** — a ready-to-call `predict_species()` function.

## Results (from this run)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| k-NN (k=5) | 0.933 | 0.944 | 0.933 | 0.933 |
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |

(Exact numbers may vary slightly depending on scikit-learn version; see the notebook's
own output for the authoritative results from your environment.)

## Inference Example

```python
import joblib
import pandas as pd

def predict_species(sepal_length, sepal_width, petal_length, petal_width):
    model = joblib.load("iris_model.pkl")
    scaler = joblib.load("iris_scaler.pkl")
    target_names = joblib.load("iris_target_names.pkl")

    input_df = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    )
    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
    return pred

print(predict_species(5.1, 3.5, 1.4, 0.2))
# Output: 'setosa'
```

## Files in This Project

| File | Description |
|---|---|
| `iris_classification.ipynb` | Main notebook: EDA, training, evaluation, inference |
| `iris_model.pkl` | Saved best model |
| `iris_scaler.pkl` | Saved `StandardScaler` for the four numeric features |
| `iris_target_names.pkl` | Species label names, in model's class order |
| `README.md` | This file |
