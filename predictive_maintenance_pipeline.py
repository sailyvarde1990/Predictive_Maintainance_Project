"""
Predictive maintenance machine-learning pipeline for manufacturing telemetry.

This script is aligned with the project report topic:
"Implementing Machine Learning Algorithms for Predictive Maintenance in Manufacturing".

It performs:
1. CSV telemetry ingestion and validation.
2. Physics-informed feature engineering.
3. Binary machine-failure prediction.
4. Chapter-3-compatible failure-vector classification.
5. Logistic Regression, Random Forest, Gradient Boosting, and optional LSTM evaluation.
6. ANOVA significance testing, latency measurement, and model serialization.

Run:
    python predictive_maintenance_pipeline.py

Optional:
    python predictive_maintenance_pipeline.py --data path/to/factory_raw_sensor_logs.csv.csv
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import joblib
    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.exceptions import UndefinedMetricWarning
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import (
        RepeatedStratifiedKFold,
        cross_val_score,
        train_test_split,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except ImportError as exc:
    raise SystemExit(
        "A required machine-learning package is missing. "
        "Install the project dependencies with:\n"
        "    pip install -r requirements.txt\n\n"
        f"Original import error: {exc}"
    ) from exc


RANDOM_STATE = 42
DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent
    / "telementry_repository"
    / "factory_raw_sensor_logs.csv.csv"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"

RAW_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

FAILURE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

CHAPTER3_VECTOR_LABELS = {
    0: "Normal",
    1: "Thermal / Heat Dissipation Failure",
    2: "Power Failure",
    3: "Tool Wear Failure",
}

FULL_VECTOR_LABELS = {
    0: "Normal",
    1: "Thermal / Heat Dissipation Failure",
    2: "Power Failure",
    3: "Tool Wear Failure",
    4: "Overstrain Failure",
    5: "Random Failure",
}


@dataclass
class ModelResult:
    name: str
    target: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    average_precision: float | None
    false_negatives: int | None
    latency_ms_per_record: float


def ensure_dependencies() -> None:
    """Print a clear message if the runtime is missing required project libraries."""
    missing: list[str] = []
    for module_name, package_name in [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("sklearn", "scikit-learn"),
        ("joblib", "joblib"),
    ]:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package_name)

    if missing:
        raise SystemExit(
            "Missing required packages: "
            + ", ".join(missing)
            + "\nInstall them with: pip install -r requirements.txt"
        )


def load_telemetry(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input CSV was not found: {path}")

    df = pd.read_csv(path)
    required = RAW_FEATURES + ["Machine failure"] + FAILURE_FLAGS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    return df


def clean_telemetry(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, enforce numeric fields, and remove incomplete records."""
    clean = df.copy()
    clean.columns = [col.strip() for col in clean.columns]

    numeric_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
        *FAILURE_FLAGS,
    ]
    for col in numeric_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    clean = clean.drop_duplicates()
    clean = clean.dropna(subset=RAW_FEATURES + ["Machine failure"] + FAILURE_FLAGS)

    for col in ["Machine failure", *FAILURE_FLAGS]:
        clean[col] = clean[col].astype(int)

    clean["Type"] = clean["Type"].astype(str).str.strip().str.upper()
    return clean.reset_index(drop=True)


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add thermodynamic and mechanical features described in the report draft."""
    engineered = df.copy()
    air_k = engineered["Air temperature [K]"]
    process_k = engineered["Process temperature [K]"]
    rpm = engineered["Rotational speed [rpm]"]
    torque = engineered["Torque [Nm]"]
    wear = engineered["Tool wear [min]"]

    engineered["Thermal differential [K]"] = process_k - air_k
    engineered["Thermal ratio"] = process_k / air_k.replace(0, np.nan)
    engineered["Rotational speed [rad/s]"] = rpm * (2 * math.pi / 60)
    engineered["Mechanical power [W]"] = torque * engineered["Rotational speed [rad/s]"]
    engineered["Torque per rpm"] = torque / rpm.replace(0, np.nan)
    engineered["Wear power index"] = wear * engineered["Mechanical power [W]"]
    engineered["Thermal stress index"] = engineered["Thermal differential [K]"] * torque
    engineered["Power temperature interaction"] = (
        engineered["Mechanical power [W]"] * engineered["Thermal differential [K]"]
    )

    return engineered.replace([np.inf, -np.inf], np.nan)


def assign_failure_vector(row: pd.Series, mode: str) -> int:
    """Assign deterministic failure category with priority for overlapping flags."""
    if int(row["Machine failure"]) == 0 and int(row[FAILURE_FLAGS].sum()) == 0:
        return 0

    if int(row["HDF"]) == 1:
        return 1
    if int(row["PWF"]) == 1:
        return 2
    if int(row["TWF"]) == 1:
        return 3
    if mode == "full_dataset":
        if int(row["OSF"]) == 1:
            return 4
        if int(row["RNF"]) == 1:
            return 5

    return -1


def build_targets(df: pd.DataFrame, vector_mode: str) -> pd.DataFrame:
    labelled = df.copy()
    labelled["binary_failure_target"] = labelled["Machine failure"].astype(int)
    labelled["failure_vector_target"] = labelled.apply(
        lambda row: assign_failure_vector(row, vector_mode), axis=1
    )
    return labelled


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {
        "UDI",
        "Product ID",
        "Machine failure",
        *FAILURE_FLAGS,
        "binary_failure_target",
        "failure_vector_target",
    }
    return [col for col in df.columns if col not in excluded]


def make_preprocessor(columns: list[str]) -> ColumnTransformer:
    categorical = [col for col in columns if col == "Type"]
    numeric = [col for col in columns if col not in categorical]

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
    )


def build_classical_models(columns: list[str]) -> dict[str, Pipeline]:
    preprocessor = make_preprocessor(columns)
    return {
        "Logistic Regression Baseline": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocess", make_preprocessor(columns)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=350,
                        max_depth=None,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocess", make_preprocessor(columns)),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=220,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def positive_scores(model: Pipeline, x_test: pd.DataFrame) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_test)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x_test)
        return np.asarray(scores)
    return None


def evaluate_model(
    name: str,
    model: Pipeline,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target: str,
) -> tuple[ModelResult, dict[str, Any]]:
    model.fit(x_train, y_train)

    start = time.perf_counter()
    y_pred = model.predict(x_test)
    latency_ms = ((time.perf_counter() - start) / len(x_test)) * 1000

    labels = sorted(pd.Series(y_test).unique().tolist())
    is_binary = len(labels) == 2 and set(labels) <= {0, 1}
    average = "binary" if is_binary else "weighted"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        precision = precision_score(y_test, y_pred, average=average, zero_division=0)
        recall = recall_score(y_test, y_pred, average=average, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=average, zero_division=0)

    roc_auc = None
    avg_precision = None
    false_negatives = None

    if is_binary:
        scores = positive_scores(model, x_test)
        if scores is not None:
            roc_auc = roc_auc_score(y_test, scores)
            avg_precision = average_precision_score(y_test, scores)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        false_negatives = int(cm[1, 0])

    result = ModelResult(
        name=name,
        target=target,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        average_precision=avg_precision,
        false_negatives=false_negatives,
        latency_ms_per_record=latency_ms,
    )

    diagnostics = {
        "classification_report": classification_report(
            y_test, y_pred, zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return result, diagnostics


def repeated_cv_scores(
    models: dict[str, Pipeline], x: pd.DataFrame, y: pd.Series, scoring: str
) -> dict[str, list[float]]:
    splitter = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=3, random_state=RANDOM_STATE
    )
    scores: dict[str, list[float]] = {}
    for name, model in models.items():
        cv = cross_val_score(model, x, y, cv=splitter, scoring=scoring, n_jobs=-1)
        scores[name] = cv.tolist()
    return scores


def anova_summary(scores: dict[str, list[float]]) -> dict[str, Any]:
    groups = [np.asarray(values) for values in scores.values()]
    f_stat, p_value = stats.f_oneway(*groups)
    return {
        "metric": "cross_validated_f1",
        "f_statistic": float(f_stat),
        "p_value": float(p_value),
        "interpretation": (
            "Model performance differences are statistically significant at alpha=0.05."
            if p_value < 0.05
            else "No statistically significant model-performance difference at alpha=0.05."
        ),
        "model_means": {name: float(np.mean(values)) for name, values in scores.items()},
        "model_std": {name: float(np.std(values)) for name, values in scores.items()},
    }


def try_train_lstm(
    df: pd.DataFrame,
    columns: list[str],
    target_col: str,
    target_name: str,
    sequence_length: int,
) -> dict[str, Any]:
    """Optional LSTM experiment. Skips cleanly when TensorFlow is unavailable."""
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError:
        return {
            "status": "skipped",
            "reason": "TensorFlow is not installed. Install tensorflow to run the LSTM experiment.",
        }

    ordered = df.sort_values("UDI") if "UDI" in df.columns else df.copy()
    x_raw = ordered[columns]
    y_raw = ordered[target_col].astype(int).to_numpy()

    classical_preprocessor = make_preprocessor(columns)
    x_processed = classical_preprocessor.fit_transform(x_raw)
    x_processed = np.asarray(x_processed, dtype="float32")

    x_seq: list[np.ndarray] = []
    y_seq: list[int] = []
    for idx in range(sequence_length, len(x_processed)):
        x_seq.append(x_processed[idx - sequence_length : idx])
        y_seq.append(int(y_raw[idx]))

    x_seq_array = np.asarray(x_seq, dtype="float32")
    y_seq_array = np.asarray(y_seq, dtype="int32")
    if len(np.unique(y_seq_array)) < 2:
        return {"status": "skipped", "reason": "LSTM target has only one class."}

    (
        x_train,
        x_test,
        y_train,
        y_test,
    ) = train_test_split(
        x_seq_array,
        y_seq_array,
        test_size=0.2,
        stratify=y_seq_array,
        random_state=RANDOM_STATE,
    )

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    output_units = 1 if len(np.unique(y_seq_array)) == 2 else len(np.unique(y_seq_array))
    output_activation = "sigmoid" if output_units == 1 else "softmax"
    loss = "binary_crossentropy" if output_units == 1 else "sparse_categorical_crossentropy"

    lstm = models.Sequential(
        [
            layers.Input(shape=(x_train.shape[1], x_train.shape[2])),
            layers.LSTM(32, dropout=0.15, recurrent_dropout=0.0),
            layers.Dense(16, activation="relu"),
            layers.Dense(output_units, activation=output_activation),
        ]
    )
    lstm.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
    lstm.fit(
        x_train,
        y_train,
        validation_split=0.15,
        epochs=10,
        batch_size=64,
        verbose=0,
    )

    start = time.perf_counter()
    probabilities = lstm.predict(x_test, verbose=0)
    latency_ms = ((time.perf_counter() - start) / len(x_test)) * 1000

    if output_units == 1:
        probability_vector = probabilities.reshape(-1)
        y_pred = (probability_vector >= 0.5).astype(int)
        roc_auc = roc_auc_score(y_test, probability_vector)
    else:
        y_pred = np.argmax(probabilities, axis=1)
        roc_auc = None

    model_file = MODEL_DIR / f"lstm_{target_name.lower().replace(' ', '_')}.keras"
    lstm.save(model_file)
    joblib.dump(classical_preprocessor, MODEL_DIR / "lstm_preprocessor.joblib")

    return {
        "status": "completed",
        "target": target_name,
        "sequence_length": sequence_length,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "roc_auc": None if roc_auc is None else float(roc_auc),
        "latency_ms_per_record": float(latency_ms),
        "model_file": str(model_file),
    }


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def dataframe_summary(df: pd.DataFrame, vector_mode: str) -> dict[str, Any]:
    vector_labels = (
        CHAPTER3_VECTOR_LABELS if vector_mode == "chapter3" else FULL_VECTOR_LABELS
    )
    vector_counts = (
        df.loc[df["failure_vector_target"] >= 0, "failure_vector_target"]
        .map(vector_labels)
        .value_counts()
        .to_dict()
    )
    return {
        "rows_after_cleaning": int(len(df)),
        "columns_after_engineering": int(df.shape[1]),
        "machine_failure_counts": df["binary_failure_target"].value_counts().to_dict(),
        "failure_flag_sums": {flag: int(df[flag].sum()) for flag in FAILURE_FLAGS},
        "product_type_counts": df["Type"].value_counts().to_dict(),
        "failure_vector_mode": vector_mode,
        "failure_vector_counts": vector_counts,
        "excluded_vector_rows": int((df["failure_vector_target"] < 0).sum()),
    }


def result_as_dict(result: ModelResult) -> dict[str, Any]:
    return {
        "name": result.name,
        "target": result.target,
        "accuracy": result.accuracy,
        "precision": result.precision,
        "recall": result.recall,
        "f1": result.f1,
        "roc_auc": result.roc_auc,
        "average_precision": result.average_precision,
        "false_negatives": result.false_negatives,
        "latency_ms_per_record": result.latency_ms_per_record,
    }


def print_table(results: list[ModelResult]) -> None:
    table = pd.DataFrame([result_as_dict(result) for result in results])
    for col in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]:
        table[col] = table[col].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    table["latency_ms_per_record"] = table["latency_ms_per_record"].map(
        lambda value: f"{value:.4f}"
    )
    print("\nMODEL EVALUATION SUMMARY")
    print(table.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predictive maintenance ML pipeline for manufacturing telemetry."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--failure-vector-mode",
        choices=["chapter3", "full_dataset"],
        default="chapter3",
        help=(
            "chapter3 keeps the report's 0-3 vector labels; full_dataset also includes "
            "OSF and RNF classes."
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument(
        "--skip-lstm",
        action="store_true",
        help="Skip the optional TensorFlow LSTM experiment.",
    )
    args = parser.parse_args()

    ensure_dependencies()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_telemetry(args.data)
    clean = clean_telemetry(raw)
    engineered = add_physics_features(clean)
    labelled = build_targets(engineered, args.failure_vector_mode)

    summary = dataframe_summary(labelled, args.failure_vector_mode)
    save_json(REPORT_DIR / "data_profile.json", summary)

    columns = feature_columns(labelled)
    x = labelled[columns]
    y_binary = labelled["binary_failure_target"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y_binary,
        test_size=args.test_size,
        stratify=y_binary,
        random_state=RANDOM_STATE,
    )

    binary_models = build_classical_models(columns)
    all_results: list[ModelResult] = []
    diagnostics: dict[str, Any] = {"binary_failure_prediction": {}}

    for name, model in binary_models.items():
        result, diag = evaluate_model(
            name,
            model,
            x_train,
            x_test,
            y_train,
            y_test,
            target="Binary machine failure",
        )
        all_results.append(result)
        diagnostics["binary_failure_prediction"][name] = diag

    cv_scores = repeated_cv_scores(binary_models, x, y_binary, scoring="f1")
    anova = anova_summary(cv_scores)
    save_json(REPORT_DIR / "anova_binary_model_comparison.json", anova)

    best_binary = max(
        [result for result in all_results if result.target == "Binary machine failure"],
        key=lambda item: (item.f1, item.recall, item.accuracy),
    )
    best_binary_model = binary_models[best_binary.name]
    joblib.dump(best_binary_model, MODEL_DIR / "best_binary_failure_model.joblib")

    vector_df = labelled[labelled["failure_vector_target"] >= 0].copy()
    y_vector = vector_df["failure_vector_target"]
    vector_models = build_classical_models(columns)
    vector_x = vector_df[columns]

    xv_train, xv_test, yv_train, yv_test = train_test_split(
        vector_x,
        y_vector,
        test_size=args.test_size,
        stratify=y_vector,
        random_state=RANDOM_STATE,
    )

    diagnostics["failure_vector_classification"] = {}
    for name, model in vector_models.items():
        result, diag = evaluate_model(
            name,
            model,
            xv_train,
            xv_test,
            yv_train,
            yv_test,
            target="Failure-vector classification",
        )
        all_results.append(result)
        diagnostics["failure_vector_classification"][name] = diag

    best_vector = max(
        [
            result
            for result in all_results
            if result.target == "Failure-vector classification"
        ],
        key=lambda item: (item.f1, item.accuracy),
    )
    best_vector_model = vector_models[best_vector.name]
    joblib.dump(best_vector_model, MODEL_DIR / "best_failure_vector_model.joblib")

    lstm_report = (
        {"status": "skipped", "reason": "Skipped by --skip-lstm."}
        if args.skip_lstm
        else try_train_lstm(
            labelled[labelled["failure_vector_target"] >= 0].copy(),
            columns,
            "binary_failure_target",
            "Binary Failure",
            args.sequence_length,
        )
    )

    results_payload = {
        "data_profile": summary,
        "classical_model_results": [result_as_dict(result) for result in all_results],
        "best_binary_model": result_as_dict(best_binary),
        "best_failure_vector_model": result_as_dict(best_vector),
        "anova": anova,
        "lstm_experiment": lstm_report,
        "diagnostics": diagnostics,
        "serialized_models": {
            "binary": str(MODEL_DIR / "best_binary_failure_model.joblib"),
            "failure_vector": str(MODEL_DIR / "best_failure_vector_model.joblib"),
        },
    }
    save_json(REPORT_DIR / "model_results.json", results_payload)

    pd.DataFrame([result_as_dict(result) for result in all_results]).to_csv(
        REPORT_DIR / "model_results.csv", index=False
    )

    print("\nDATA PROFILE")
    print(json.dumps(summary, indent=2))
    print_table(all_results)
    print("\nANOVA SUMMARY")
    print(json.dumps(anova, indent=2))
    print("\nBEST SERIALIZED MODELS")
    print(f"Binary failure model: {MODEL_DIR / 'best_binary_failure_model.joblib'}")
    print(f"Failure-vector model: {MODEL_DIR / 'best_failure_vector_model.joblib'}")
    print(f"\nDetailed outputs saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
