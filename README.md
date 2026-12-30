# SmartMove: Human Activity Recognition from Smartphone Sensor Features

Machine learning project that classifies **6 human activities** (walking, walking upstairs,
walking downstairs, sitting, standing, laying) from **561 pre-computed features** of smartphone
accelerometer and gyroscope signals, with a Streamlit demo application.

![Demo application](reports/figures/app_predictions.png)

## Objectives
- Compare several classifiers with a leakage-free, subject-aware protocol.
- Choose a model using both predictive quality and prediction time.
- Provide a small inference application.

## Features
- Exploratory data analysis (correlations, PCA)
- Baselines and hyperparameter search for Logistic Regression, linear SVM, RBF SVM, KNN and Random Forest
- Feature selection study (`SelectKBest`) and permutation importance
- Streamlit app: predict a stored sample or an uploaded CSV, with input validation and class probabilities

The application interface, code comments and report are in **French**.

## Technologies
Python, NumPy, pandas, SciPy, scikit-learn, joblib, Matplotlib, seaborn, Streamlit, Jupyter

## Pipeline
```
561 UCI HAR features -> scaling (and optional selection) inside a scikit-learn Pipeline
  -> GroupKFold(5) search by participant (macro F1) -> evaluation on the official test set
  -> saved pipeline (joblib) -> Streamlit inference app
```

## Project structure
```
├── app.py          Streamlit application (inference only)
├── src/            data loading, pipelines, tuning, evaluation, selection, interpretation
├── notebooks/      01 to 06, to be run in order
├── models/         saved pipelines
├── reports/        result tables, figures, demo samples
├── data/           download instructions (dataset not included)
└── documents/      technical report (PDF, French)
```

## Installation
Requires **Python 3.12 or newer**.
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

## Run the application
```bash
streamlit run app.py
```
The app works without downloading the dataset. To try the upload mode, use
`reports/app_samples_561_features.csv`. It does **not** process raw phone signals: the 561 features
must already be computed, with the same names and order.

## Reproduce the experiments
Download the dataset ([instructions](data/README.md)), start `jupyter notebook`, then run in order:

| Notebook | Content | Approx. duration |
|---|---|---|
| `01_eda` | exploration, correlations, PCA | 1 min |
| `02_baseline` | default models, effect of scaling on KNN | 1 min |
| `03_tuning` | hyperparameter search, saves models | 10 to 15 min |
| `04_evaluation` | official test set evaluation | 1 min |
| `05_feature_selection` | F1 and timing studies | 1 min |
| `06_interpretation` | permutation importance, error analysis, demo samples | 2 min |

`models/knn_tuned.pkl` is not versioned (size): run `03_tuning` before `04_evaluation`.
Random seed: 42. Timings depend on the machine.

## Results
Official split: 7,352 training observations (21 subjects), 2,947 test observations (9 other subjects).

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Linear SVM | 0.9617 | 0.9634 | 0.9607 | 0.9615 |
| RBF SVM | 0.9569 | 0.9591 | 0.9555 | 0.9565 |
| Logistic Regression | 0.9498 | 0.9531 | 0.9488 | 0.9500 |
| Random Forest | 0.9247 | 0.9259 | 0.9210 | 0.9223 |
| KNN | 0.8870 | 0.8992 | 0.8810 | 0.8833 |

Linear SVM has the best F1. **Logistic Regression** is used in the app because it predicts much
faster (more than 10 times in the recorded runs) for a macro F1 lower by about 0.0115.
The choice relies on cross-validation and prediction cost.

![F1 per class](reports/figures/f1_par_classe.png)

## Limitations
- Only 9 test subjects, and errors concentrate on a few of them.
- Sitting/standing confusion accounts for about 52% of Logistic Regression errors.
- Probabilities are not calibrated.
- The test set was reused in notebook 06 (interpretation and demo samples); no hyperparameter was changed afterwards.
- Only `SelectKBest` was tried for feature reduction.
- Not tested on new phones; raw signals are not supported.

## Author
Yosr Rahali (IoT3), Faculté des Sciences de Tunis. Course project, 2026–2027.

## References
D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz,
*A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013.
Dataset license: CC BY 4.0, see [data/README.md](data/README.md).
