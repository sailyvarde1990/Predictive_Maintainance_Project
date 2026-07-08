# Predictive Maintenance ML Project

This project implements the code pipeline for the report topic **"Implementing Machine Learning Algorithms for Predictive Maintenance in Manufacturing"**.

The script is aligned with the first three chapters of the report draft:

- automated telemetry CSV ingestion
- data cleaning and validation
- physics-informed features such as thermal differential and mechanical power
- binary machine-failure prediction
- failure-vector classification using the Chapter 3 label contract
- Logistic Regression, Random Forest, Gradient Boosting, and optional LSTM evaluation
- ANOVA validation, latency measurement, and model serialization

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `py` is unavailable, install Python 3.10 or newer and run the same commands with `python`.

The LSTM experiment is optional. To run it, install TensorFlow after the core setup:

```powershell
pip install tensorflow
```

## Run

```powershell
python predictive_maintenance_pipeline.py
```

To include every dataset failure mode in the multi-class target:

```powershell
python predictive_maintenance_pipeline.py --failure-vector-mode full_dataset
```

To run only the classical Scikit-Learn models:

```powershell
python predictive_maintenance_pipeline.py --skip-lstm
```

## Outputs

The script creates:

- `outputs/reports/data_profile.json`
- `outputs/reports/model_results.json`
- `outputs/reports/model_results.csv`
- `outputs/reports/anova_binary_model_comparison.json`
- `outputs/models/best_binary_failure_model.joblib`
- `outputs/models/best_failure_vector_model.joblib`

These files can be used directly for Chapters 4 and 5 tables, result discussion, screenshots, and model deployment notes.
