# Beyond Predictive Performance: Evaluating Prediction and Feature-Importance Stability in Small-Sample Clinical Machine Learning

An empirical research investigating the reliability, stability, and interpretability of machine learning models trained on small clinical datasets.

## Overview

Machine learning models can achieve promising predictive performance on small clinical datasets. However, high accuracy or ROC-AUC alone does not necessarily indicate that a model is reliable.

Predictions may vary when the training data changes, and the features identified as important may not remain consistent across different training samples.

This project investigates these challenges by examining predictive performance, patient-level prediction stability, feature-importance stability, and the effect of training sample size.

The study builds upon an existing cardiovascular disease classification pipeline and extends the investigation towards a broader empirical analysis across multiple small clinical datasets.

**Project status:** Initial cardiovascular disease classification experiments completed. Extended stability and multi-dataset experiments are planned and under development.

## Research Question

**How stable are machine learning predictions and feature-importance estimates when models are trained on small clinical datasets, and how does this stability vary across algorithms and training sample sizes?**

## Research Objectives

1. Evaluate predictive performance across different machine learning algorithms.
2. Investigate patient-level prediction variability across bootstrap-trained models.
3. Measure the consistency of feature-importance estimates across repeated training samples.
4. Examine the effect of training sample size on predictive and feature-ranking stability.
5. Compare model discrimination and probability calibration.
6. Investigate the sensitivity of model interpretations to regularisation and model choice.
7. Evaluate whether the observed patterns are consistent across different clinical datasets.

## Research Datasets


| Dataset | Observations | Features | Status |
|---|---:|---:|---|
| UCI Heart Disease (Cleveland) | 303 | 13 | Initial analysis completed |
| Pima Indians Diabetes | 768 | 8 | Planned |
| Breast Cancer Wisconsin (Diagnostic) | 569 | 30 | Planned |


**Dataset sources:**

- [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

## Research Methodology

### 1. Exploratory Data Analysis

The initial cardiovascular dataset analysis includes:

- Dataset structure and descriptive statistics.
- Missing-value analysis.
- Numerical and categorical feature distributions.
- Target distribution and class balance.
- Statistical association analysis.

A chi-square test was conducted to examine the association between chest pain type and the binary target.

### 2. Data Preprocessing

The initial cardiovascular classification pipeline uses:

- Stratified train-test splitting.
- Median imputation for numerical features.
- Most-frequent-value imputation for categorical features.
- Standard scaling for numerical features.
- One-hot encoding for categorical features.

Preprocessing is integrated into Scikit-learn pipelines to reduce the risk of data leakage during cross-validation.

### 3. Predictive Modelling

The initial experiments compare:

- Logistic Regression.
- Random Forest.

Planned extensions include:

- L1-regularised Logistic Regression.
- L2-regularised Logistic Regression.
- XGBoost.

Model performance will be evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

### 4. Prediction Stability Analysis

A bootstrap-based experimental framework is planned to investigate how predictions change when models are trained on different resampled versions of the training data.

The proposed procedure involves:

1. Generating bootstrap samples from the training set.
2. Training a model independently on each sample.
3. Evaluating each trained model on the same fixed evaluation observations.
4. Recording patient-level predicted probabilities.
5. Quantifying prediction variability.

Planned measurements include:

- Mean predicted probability.
- Standard deviation of predicted probabilities.
- Percentile-based uncertainty intervals.

This analysis will help investigate the sensitivity of individual predictions to changes in training samples.

### 5. Feature-Importance Stability Analysis

The project will investigate whether machine learning models consistently identify the same important features across repeated training samples.

Planned interpretation methods include:

- Logistic Regression coefficients.
- Permutation Feature Importance.
- SHAP values.

Feature-ranking consistency will be investigated using:

**Jaccard Similarity**

To measure the overlap between top-K feature sets across bootstrap models.

**Kendall's Tau**

To examine consistency in feature-ranking order.

The analysis will focus on both feature-selection consistency and ranking stability.

### 6. Sample-Size Sensitivity Experiments

The effect of training sample size on model stability will be investigated using repeated subsampling experiments.

Planned training-data proportions:

- 30%
- 50%
- 70%
- 100%

For each sample size, repeated model training and evaluation will be used to examine changes in:

- Predictive performance.
- Patient-level prediction variability.
- Feature-importance consistency.
- Probability calibration.

### 7. Calibration and Predictive Uncertainty

Predictive performance alone does not establish whether predicted probabilities are reliable.

The planned calibration analysis includes:

- Brier Score.
- Calibration curves.
- Expected Calibration Error (ECE).
- Additional probability calibration diagnostics where appropriate.

The study will investigate whether models with similar discrimination performance differ in probability calibration and prediction stability.

## Initial Experimental Results: UCI Heart Disease

The following results are from the completed initial cardiovascular classification experiments. They are not results of the planned multi-dataset stability study.

**Dataset characteristics**

| Property | Value |
|---|---:|
| Observations | 303 |
| Input features | 13 |
| Training observations | 242 |
| Testing observations | 61 |

The original target variable `num` was converted into a binary classification target:

- `0`: No recorded disease.
- `1`: Recorded disease (`num > 0`).

This target represents recorded disease status in the dataset, not future cardiovascular risk or a clinical diagnosis.

### Initial Model Comparison

Five-fold stratified cross-validation:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.847 ± 0.010 | 0.814 ± 0.023 |
| Precision | 0.877 ± 0.054 | 0.797 ± 0.027 |
| Recall | 0.783 ± 0.046 | 0.801 ± 0.080 |
| F1-score | 0.825 ± 0.007 | 0.796 ± 0.036 |
| ROC-AUC | 0.902 ± 0.014 | 0.894 ± 0.033 |

Logistic Regression achieved stronger mean accuracy, precision, F1-score, and ROC-AUC. Random Forest achieved slightly higher mean recall.

### Hyperparameter Tuning

GridSearchCV was used to investigate the Logistic Regression regularisation parameter:

`C = [0.001, 0.01, 0.1, 1, 10, 100]`

Best parameter: `C = 1`

Best mean cross-validation ROC-AUC: `0.9025`

### Held-Out Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.885 |
| Precision | 0.839 |
| Recall | 0.929 |
| F1-score | 0.881 |
| ROC-AUC | 0.966 |

These results represent an initial internal evaluation on a relatively small dataset. Independent external validation is required before drawing conclusions about performance on other populations.

## Initial Model Interpretability Experiments

The completed cardiovascular analysis includes Logistic Regression coefficient interpretation.

Two separately fitted models were used for the numerical and categorical odds-ratio analyses.

The numerical feature analysis used standardised predictors. The categorical feature analysis used a separate reference-category encoding model.

Some categorical features with bootstrap percentile intervals entirely above zero included:

- `ca_1.0`
- `ca_2.0`
- `cp_4.0`
- `thal_7.0`
- `sex_1.0`
- `ca_3.0`
- `slope_2.0`

The initial coefficient bootstrap analysis used 300 resamples.

A regularisation sensitivity experiment also examined coefficient changes across different values of `C`.

These experiments provide the foundation for the broader prediction and feature-importance stability investigation.

## Repository Structure

```text
cardiovascular-risk-prediction/
│
├── data/
│   └── raw/
│       └── heart_disease_data.csv
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training_and_evaluation.ipynb
│   └── 04_model_interpretation.ipynb
│
├── .gitignore
├── README.md
└── requirements.txt
```

Additional notebooks will be introduced as the research experiments are implemented.

Raw datasets are excluded from version control.

## Technologies and Tools

**Programming and data analysis**
- Python
- NumPy
- Pandas
- SciPy

**Machine Learning**
- Scikit-learn
- Logistic Regression
- Random Forest
- XGBoost (planned)

**Interpretability and Stability Analysis**
- SHAP (planned)
- Permutation Feature Importance
- Bootstrap Resampling
- Jaccard Similarity
- Kendall's Tau

**Visualisation**
- Matplotlib
- Seaborn

**Development**
- Jupyter Notebook
- Git and GitHub

## Reproducibility

Clone the repository:

```bash
git clone https://github.com/divyamohan6388-droid/cardiovascular-risk-prediction.git
cd cardiovascular-risk-prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

For the initial cardiovascular experiments, place the downloaded UCI dataset at:

```text
data/raw/heart_disease_data.csv
```

Run the existing notebooks in numerical order.

## Limitations

- The initial cardiovascular dataset contains only 303 observations.
- Current results are based on one dataset subset.
- The initial held-out test set is relatively small.
- Internal performance does not establish generalisation to independent clinical populations.
- Feature associations do not establish causality.
- Model coefficients can be sensitive to regularisation and correlated predictors.
- Bootstrap-based uncertainty estimates depend on the resampling procedure.
- The extended prediction-stability and multi-dataset experiments have not yet been completed.
- No clinical validation or deployment has been performed.

## Future Research Directions

- Complete bootstrap-based patient-level prediction stability experiments.
- Quantify feature-ranking consistency across repeated training samples.
- Compare model interpretation methods.
- Investigate the relationship between sample size and model stability.
- Extend experiments to additional clinical datasets.
- Evaluate probability calibration and uncertainty.
- Investigate external validation and cross-dataset generalisation.

## Author

**Undergraduate Student – Computer Science and Data Analytics**

Indian Institute of Technology Patna

Research interests: Data Science, Statistics, Machine Learning, Artificial Intelligence, and Reliable Clinical Machine Learning.

GitHub: [divyamohan6388-droid](https://github.com/divyamohan6388-droid)

---

*This project is an independent undergraduate research-oriented investigation for educational and empirical purposes. It is not a clinically validated diagnostic system.*
