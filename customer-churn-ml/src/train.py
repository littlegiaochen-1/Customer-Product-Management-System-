"""End-to-end, reproducible Telco customer churn project.

The numbered functions mirror the project steps documented in README.md.
Run from the project directory with:

    python src/train.py
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy import sparse
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
TARGET = "Churn"


def step_1_download_data(data_path: Path, data_url: str = DATA_URL) -> None:
    """Download the public IBM dataset only when it is not already present."""
    if data_path.exists():
        print(f"[Step 1] Reusing dataset: {data_path}")
        return

    data_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Step 1] Downloading dataset from {data_url}")
    urllib.request.urlretrieve(data_url, data_path)


def step_2_load_and_clean(data_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the CSV, validate its schema, and fix known data-quality issues."""
    df = pd.read_csv(data_path)
    required = {
        "customerID",
        "tenure",
        "Contract",
        "MonthlyCharges",
        "TotalCharges",
        TARGET,
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    raw_shape = list(df.shape)
    duplicate_customer_ids = int(df["customerID"].duplicated().sum())

    # TotalCharges contains blank strings for a small number of new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total_charges = int(df["TotalCharges"].isna().sum())

    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    if df[TARGET].isna().any():
        raise ValueError("Unexpected values found in the Churn target column.")

    # customerID is an identifier, not a behavioral predictor.
    df = df.drop(columns=["customerID"])

    audit = {
        "raw_shape": raw_shape,
        "modeling_shape": list(df.shape),
        "duplicate_customer_ids": duplicate_customer_ids,
        "missing_total_charges": missing_total_charges,
        "churn_rate": float(df[TARGET].mean()),
    }
    print(
        "[Step 2] Loaded "
        f"{raw_shape[0]:,} rows; churn rate={audit['churn_rate']:.3f}; "
        f"missing TotalCharges={missing_total_charges}"
    )
    return df, audit


def step_3_create_eda_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    """Create two compact EDA charts used to understand the target."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    churn_labels = df[TARGET].map({0: "No", 1: "Yes"})
    sns.countplot(x=churn_labels, hue=churn_labels, legend=False)
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Customers")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_churn_distribution.png", dpi=160)
    plt.close()

    contract_churn = (
        df.groupby("Contract", observed=True)[TARGET]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    plt.figure(figsize=(7, 4))
    sns.barplot(
        data=contract_churn,
        x="Contract",
        y=TARGET,
        hue="Contract",
        legend=False,
    )
    plt.title("Observed Churn Rate by Contract Type")
    plt.xlabel("Contract")
    plt.ylabel("Churn rate")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output_dir / "eda_churn_by_contract.png", dpi=160)
    plt.close()
    print("[Step 3] Saved EDA charts.")


def step_4_split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified held-out test set."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        "[Step 4] Stratified split: "
        f"train={len(X_train):,}, test={len(X_test):,}"
    )
    return X_train, X_test, y_train, y_test


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build leakage-safe numerical and categorical transformations."""
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def step_5_build_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Pipeline]:
    """Create three independent candidate pipelines."""
    negative_to_positive_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2_000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negative_to_positive_ratio,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }
    pipelines = {
        name: Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(X_train)),
                ("model", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }
    print("[Step 5] Built three independent model pipelines.")
    return pipelines


def step_6_cross_validate_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    output_dir: Path,
) -> tuple[pd.DataFrame, StratifiedKFold]:
    """Compare every model with the same five stratified folds."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }
    rows: list[dict[str, Any]] = []

    for name, pipeline in models.items():
        print(f"[Step 6] Five-fold cross-validation: {name}")
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )
        row: dict[str, Any] = {"model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"cv_{metric}_mean"] = float(np.mean(values))
            row[f"cv_{metric}_std"] = float(np.std(values))
        rows.append(row)

    results = (
        pd.DataFrame(rows)
        .sort_values("cv_roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    results.to_csv(output_dir / "cross_validation_results.csv", index=False)
    print("\nCross-validation comparison:")
    print(
        results[
            [
                "model",
                "cv_roc_auc_mean",
                "cv_f1_mean",
                "cv_recall_mean",
                "cv_precision_mean",
            ]
        ].round(3).to_string(index=False)
    )
    return results, cv


def select_f1_threshold(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[float, float]:
    """Select a threshold from out-of-fold training predictions, never test data."""
    probabilities = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, probabilities)
    f1_values = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    best_index = int(np.nanargmax(f1_values))
    return float(thresholds[best_index]), float(f1_values[best_index])


def classification_metrics(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


def step_7_fit_and_test_final_model(
    models: dict[str, Pipeline],
    cv_results: pd.DataFrame,
    cv: StratifiedKFold,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> tuple[str, Pipeline, dict[str, Any]]:
    """Select by mean CV ROC-AUC, tune threshold on training folds, test once."""
    best_model_name = str(cv_results.iloc[0]["model"])
    selected_pipeline = clone(models[best_model_name])

    selected_threshold, oof_f1 = select_f1_threshold(
        selected_pipeline, X_train, y_train, cv
    )
    selected_pipeline.fit(X_train, y_train)
    probabilities = selected_pipeline.predict_proba(X_test)[:, 1]

    default_metrics = classification_metrics(y_test, probabilities, threshold=0.5)
    selected_metrics = classification_metrics(
        y_test, probabilities, threshold=selected_threshold
    )
    report = {
        "selection_rule": "highest mean five-fold CV ROC-AUC",
        "selected_model": best_model_name,
        "threshold_rule": "maximum F1 on out-of-fold training predictions",
        "out_of_fold_f1_at_selected_threshold": oof_f1,
        "test_at_default_threshold": default_metrics,
        "test_at_selected_threshold": selected_metrics,
    }
    with (output_dir / "final_test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    selected_predictions = (probabilities >= selected_threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        selected_predictions,
        display_labels=["No churn", "Churn"],
        cmap="Blues",
        colorbar=False,
    )
    plt.title(f"{best_model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title(f"{best_model_name} ROC Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close()

    print(f"\n[Step 7] Selected model: {best_model_name}")
    print(f"Threshold selected without test data: {selected_threshold:.3f}")
    print("Final held-out test metrics:")
    for metric, value in selected_metrics.items():
        print(f"  {metric}: {value:.3f}")
    return best_model_name, selected_pipeline, report


def step_8_create_shap_explanation(
    fitted_pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save global SHAP importance for the selected fitted model."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    background_raw = X_train.sample(
        n=min(300, len(X_train)), random_state=RANDOM_STATE
    )
    explanation_raw = X_test.sample(n=min(500, len(X_test)), random_state=RANDOM_STATE)
    background = preprocessor.transform(background_raw)
    explanation_data = preprocessor.transform(explanation_raw)
    if sparse.issparse(background):
        background = background.toarray()
    if sparse.issparse(explanation_data):
        explanation_data = explanation_data.toarray()

    if hasattr(estimator, "coef_"):
        explainer = shap.LinearExplainer(estimator, background)
    else:
        explainer = shap.TreeExplainer(estimator)

    explanation = explainer(explanation_data)
    shap_values = np.asarray(explanation.values)
    if shap_values.ndim == 3:
        # Binary tree classifiers may return one SHAP matrix per output class.
        shap_values = shap_values[:, :, 1]

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap_direction": shap_values.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(output_dir / "shap_feature_importance.csv", index=False)

    top = importance.head(15).sort_values("mean_abs_shap")
    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("Transformed feature")
    plt.title("Global SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_feature_importance.png", dpi=160)
    plt.close()
    print("[Step 8] Saved SHAP feature importance.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    project_dir = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--data-path",
        type=Path,
        default=project_dir / "data" / "raw" / "Telco-Customer-Churn.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "outputs",
    )
    parser.add_argument("--data-url", default=DATA_URL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    step_1_download_data(args.data_path, args.data_url)
    df, audit = step_2_load_and_clean(args.data_path)
    with (args.output_dir / "data_audit.json").open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=2)
    step_3_create_eda_outputs(df, args.output_dir)
    X_train, X_test, y_train, y_test = step_4_split_data(df)
    models = step_5_build_models(X_train, y_train)
    cv_results, cv = step_6_cross_validate_models(
        models, X_train, y_train, args.output_dir
    )
    _, fitted_pipeline, _ = step_7_fit_and_test_final_model(
        models,
        cv_results,
        cv,
        X_train,
        X_test,
        y_train,
        y_test,
        args.output_dir,
    )
    step_8_create_shap_explanation(
        fitted_pipeline, X_train, X_test, args.output_dir
    )
    print(f"\nDone. Reproducible outputs are in: {args.output_dir}")


if __name__ == "__main__":
    main()
