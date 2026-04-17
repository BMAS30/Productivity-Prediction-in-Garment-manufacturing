"""
garment_productivity_pipeline.py
=================================
Modular ML pipeline for predicting garment worker productivity.

Usage
-----
    # Running the full pipeline from the command line:
    python garment_productivity_pipeline.py --config config.yaml

    # Import individual stages in a notebook or script:
    from garment_productivity_pipeline import (
        load_data, clean_data, engineer_features,
        temporal_split, encode_features,
        train_random_forest, train_xgboost,
        evaluate_model, find_optimal_threshold,
        run_shap_analysis, run_full_pipeline,
    )

Configuration (config.yaml)
---------------------------
    input_data:
      file_1: data/garments_worker_productivity.csv

    paths:
      models:  models/
      figures: figures/

    features:
      model_features:
        - department
        - day
        - quarter
        - team
        - targeted_productivity
        - smv
        - over_time
        - idle_time
        - no_of_style_change
        - no_of_workers
        - overtime_per_worker
        - incentive_per_worker
        - idle_rate
        - wip_per_worker
        - has_incentive
        - has_idle
        - has_style_change
        - high_idle
        - idle_bucket
        - week
      target_col: met_target
      vif_features:
        - team
        - targeted_productivity
        - smv
        - over_time
        - idle_time
        - no_of_style_change
        - no_of_workers
        - overtime_per_worker
        - incentive_per_worker
        - idle_rate
        - wip_per_worker
        - has_incentive
        - has_idle
        - has_style_change
        - high_idle
        - week

    split:
      train_ratio: 0.8

    random_forest:
      n_estimators: 300
      min_samples_leaf: 3
      class_weight: balanced
      random_state: 42

    xgboost:
      n_estimators: 300
      max_depth: 4
      learning_rate: 0.05
      subsample: 0.8
      colsample_bytree: 0.8
      random_state: 42

    threshold:
      min_recall_class0: 0.85

    shap:
      sample_size: 500
"""

# ── Standard library ─────────────────────────────────────────────────────────
import argparse
import json
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from statsmodels.stats.outliers_influence import variance_inflation_factor
from xgboost import XGBClassifier


# ═════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str = "config.yaml") -> dict:
    """Load and return the YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def setup_paths(config: dict) -> dict:
    """
    Create output directories from config and return a dict of Path objects.

    Returns
    -------
    dict with keys: models, figures
    """
    paths = {
        "models":  Path(config.get("paths", {}).get("models",  "models/")),
        "figures": Path(config.get("paths", {}).get("figures", "figures/")),
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


# ═════════════════════════════════════════════════════════════════════════════
# 2. DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_data(config: dict) -> pd.DataFrame:
    """
    Load raw dataset from path specified in config.

    Parameters
    ----------
    config : dict
        Loaded YAML config. Must contain config["input_data"]["file_1"].

    Returns
    -------
    pd.DataFrame — raw, unmodified dataframe.
    """
    path = config["input_data"]["file_1"]
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# 3. DATA CLEANING
# ═════════════════════════════════════════════════════════════════════════════

def clean_data(
    df: pd.DataFrame,
    department_map: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Apply all cleaning steps to the raw dataframe.

    Steps
    -----
    - Parse date column to datetime
    - Strip whitespace from text columns
    - Standardise department names (typo correction)
    - Clamp actual_productivity to [0, 1]
    - Impute WIP = 0 for finishing (structural absence, not missing data)

    Parameters
    ----------
    df              : Raw dataframe.
    department_map  : Dict of name corrections. Defaults to known typos.

    Returns
    -------
    pd.DataFrame — cleaned copy.
    """
    if department_map is None:
        department_map = {"sweing": "sewing", "finishing ": "finishing"}

    data = df.copy()

    # Date
    data["date"] = pd.to_datetime(data["date"])

    # Strip text columns
    for col in ["quarter", "department", "day"]:
        data[col] = data[col].astype(str).str.strip()

    # Department name correction
    data["department"] = data["department"].replace(department_map)

    # Clamp target
    data["actual_productivity"] = data["actual_productivity"].clip(upper=1.0)

    # WIP: structurally zero for finishing (not missing data)
    data.loc[data["department"] == "finishing", "wip"] = 0

    print(f"Departments after cleaning: {sorted(data['department'].unique())}")
    print(f"Date range: {data['date'].min().date()} → {data['date'].max().date()}")
    print(f"Remaining missing values: {data.isnull().sum().sum()}")
    return data


# ═════════════════════════════════════════════════════════════════════════════
# 4. FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def engineer_features(
    data: pd.DataFrame,
    idle_threshold: float = 0.20,
    idle_bins: Optional[list] = None,
    idle_labels: Optional[list] = None,
) -> pd.DataFrame:
    """
    Create all derived features and the binary target variable.

    New columns
    -----------
    Per-worker ratios    : overtime_per_worker, incentive_per_worker,
                           idle_rate, wip_per_worker
    Binary flags         : has_incentive, has_idle, has_style_change
    Idle intensity       : high_idle, idle_bucket
    Calendar             : month, week, day_of_month, is_month_start, is_month_end
    Target               : met_target

    Parameters
    ----------
    idle_threshold : Fraction above which a team is flagged as high_idle.
    idle_bins      : Cut points for idle_bucket. Defaults to [-inf, 0.05, 0.20, inf].
    idle_labels    : Labels for idle_bucket. Defaults to low/medium/high_idle.

    Returns
    -------
    pd.DataFrame — copy with all new columns appended, sorted by date.
    """
    if idle_bins is None:
        idle_bins = [-np.inf, 0.05, 0.20, np.inf]
    if idle_labels is None:
        idle_labels = ["low_idle", "medium_idle", "high_idle"]

    data = data.copy()

    # Avoid division by zero
    workers = data["no_of_workers"].replace(0, np.nan)

    # Per-worker ratios
    data["overtime_per_worker"]  = data["over_time"] / workers
    data["incentive_per_worker"] = data["incentive"]  / workers
    data["idle_rate"]            = data["idle_men"]   / workers
    data["wip_per_worker"]       = data["wip"]        / workers

    # Binary flags
    data["has_incentive"]    = (data["incentive"]           > 0).astype(int)
    data["has_idle"]         = (data["idle_time"]           > 0).astype(int)
    data["has_style_change"] = (data["no_of_style_change"]  > 0).astype(int)

    # Idle intensity
    data["high_idle"]   = (data["idle_rate"] > idle_threshold).astype(int)
    data["idle_bucket"] = pd.cut(
        data["idle_rate"], bins=idle_bins, labels=idle_labels
    )

    # Calendar
    data["month"]         = data["date"].dt.month
    data["week"]          = data["date"].dt.isocalendar().week.astype(int)
    data["day_of_month"]  = data["date"].dt.day
    data["is_month_start"]= data["date"].dt.is_month_start.astype(int)
    data["is_month_end"]  = data["date"].dt.is_month_end.astype(int)

    # Target
    data["met_target"] = (
        data["actual_productivity"] >= data["targeted_productivity"]
    ).astype(int)

    # Sort chronologically
    data = data.sort_values("date").reset_index(drop=True)

    print(f"Target balance: {data['met_target'].mean():.1%} positive")
    print(
        f"Idle bucket distribution:\n"
        f"{data.groupby('idle_bucket', observed=False)['met_target'].mean().round(3)}"
    )
    return data


# ═════════════════════════════════════════════════════════════════════════════
# 5. VIF DIAGNOSTICS
# ═════════════════════════════════════════════════════════════════════════════

def compute_vif(data: pd.DataFrame, features: list) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor for a list of numeric features.

    Parameters
    ----------
    data     : DataFrame containing the features.
    features : List of numeric column names to include.

    Returns
    -------
    pd.DataFrame with columns ['feature', 'VIF'], sorted descending.
    """
    X = data[features].copy().fillna(data[features].median())
    X["const"] = 1

    vif_df = pd.DataFrame({
        "feature": X.columns,
        "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    })
    vif_df = (
        vif_df[vif_df["feature"] != "const"]
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )
    return vif_df


# ═════════════════════════════════════════════════════════════════════════════
# 6. TRAIN / TEST SPLIT
# ═════════════════════════════════════════════════════════════════════════════

def temporal_split(
    data: pd.DataFrame,
    model_features: list,
    target_col: str,
    train_ratio: float = 0.8,
) -> tuple:
    """
    Perform a walk-forward temporal split by date.

    Rows are split by unique dates (not rows), so no date leaks across
    the boundary. This mirrors real deployment: train on history,
    evaluate on the future.

    Parameters
    ----------
    data           : Engineered dataframe with a 'date' column.
    model_features : List of feature column names.
    target_col     : Name of the binary target column.
    train_ratio    : Fraction of unique dates to use for training.

    Returns
    -------
    X_train, X_test, y_train, y_test, train_data, test_data
    """
    model_data = data[model_features + ["date", target_col]].copy()
    model_data = model_data.sort_values("date").reset_index(drop=True)

    unique_dates = sorted(model_data["date"].dt.normalize().unique())
    split_idx    = int(len(unique_dates) * train_ratio)

    train_dates  = unique_dates[:split_idx]
    test_dates   = unique_dates[split_idx:]

    train_data = model_data[model_data["date"].dt.normalize().isin(train_dates)].copy()
    test_data  = model_data[model_data["date"].dt.normalize().isin(test_dates)].copy()

    X_train = train_data[model_features].copy()
    y_train = train_data[target_col].copy()
    X_test  = test_data[model_features].copy()
    y_test  = test_data[target_col].copy()

    print(f"Training period : {train_data['date'].min().date()} → {train_data['date'].max().date()}")
    print(f"Test period     : {test_data['date'].min().date()} → {test_data['date'].max().date()}")
    print(f"Train shape     : {X_train.shape}  |  class balance: {y_train.mean():.3f}")
    print(f"Test  shape     : {X_test.shape}   |  class balance: {y_test.mean():.3f}")

    return X_train, X_test, y_train, y_test, train_data, test_data


# ═════════════════════════════════════════════════════════════════════════════
# 7. ENCODING
# ═════════════════════════════════════════════════════════════════════════════

def encode_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    paths: dict,
    target_col: str,
    model_features: list,
) -> tuple:
    """
    One-hot encode categorical columns and align test to training schema.

    Saves feature metadata (raw + encoded column names) to
    paths['models'] / model_metadata.json for use at inference time.

    Parameters
    ----------
    X_train, X_test  : Feature matrices before encoding.
    paths            : Dict with 'models' Path.
    target_col       : Target column name (saved to metadata).
    model_features   : Raw feature list (saved to metadata).

    Returns
    -------
    X_train_encoded, X_test_encoded (both pd.DataFrame)
    """
    X_train_enc = pd.get_dummies(X_train, drop_first=True)
    X_test_enc  = pd.get_dummies(X_test,  drop_first=True)

    # Align: test gets same columns as train, filled with 0 if absent
    X_train_enc, X_test_enc = X_train_enc.align(
        X_test_enc, join="left", axis=1, fill_value=0
    )

    print(f"Encoded train shape : {X_train_enc.shape}")
    print(f"Encoded test shape  : {X_test_enc.shape}")

    # Persist metadata
    metadata = {
        "model_features":       model_features,
        "encoded_feature_names": X_train_enc.columns.tolist(),
        "target_col":           target_col,
    }
    meta_path = paths["models"] / "model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata saved → {meta_path}")

    return X_train_enc, X_test_enc


# ═════════════════════════════════════════════════════════════════════════════
# 8. MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    paths: dict,
    n_estimators: int = 300,
    min_samples_leaf: int = 3,
    class_weight: str = "balanced",
    random_state: int = 42,
    filename: str = "random_forest_model.joblib",
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier and save it to disk.

    Parameters
    ----------
    n_estimators     : Number of trees.
    min_samples_leaf : Min samples per leaf (regularisation).
    class_weight     : 'balanced' or 'balanced_subsample'.
    random_state     : Reproducibility seed.
    filename         : Output filename under paths['models'].

    Returns
    -------
    Fitted RandomForestClassifier.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    out_path = paths["models"] / filename
    joblib.dump(model, out_path)
    print(f"Random Forest saved → {out_path}")
    return model


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    paths: dict,
    n_estimators: int = 300,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42,
    filename: str = "xgboost_model.joblib",
) -> XGBClassifier:
    """
    Train an XGBoost classifier and save it to disk.

    scale_pos_weight is computed automatically from y_train class ratio.

    Returns
    -------
    Fitted XGBClassifier.
    """
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        verbosity=0,
    )
    model.fit(X_train, y_train)

    out_path = paths["models"] / filename
    joblib.dump(model, out_path)
    print(f"XGBoost saved → {out_path}")
    return model


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    paths: dict,
    n_iter: int = 20,
    n_splits: int = 5,
    random_state: int = 42,
    filename: str = "random_forest_tuned.joblib",
) -> RandomForestClassifier:
    """
    Tune Random Forest hyperparameters using RandomizedSearchCV
    with TimeSeriesSplit (preserves temporal order during CV).

    Returns
    -------
    Best fitted RandomForestClassifier.
    """
    param_grid = {
        "n_estimators":     [200, 300, 500],
        "max_depth":        [None, 10, 20],
        "min_samples_leaf": [2, 3, 5],
        "max_features":     ["sqrt", "log2"],
    }
    tscv = TimeSeriesSplit(n_splits=n_splits)
    search = RandomizedSearchCV(
        RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        param_grid,
        n_iter=n_iter,
        cv=tscv,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"Best RF params : {search.best_params_}")
    print(f"Best CV AUC    : {search.best_score_:.4f}")

    best = search.best_estimator_
    out_path = paths["models"] / filename
    joblib.dump(best, out_path)
    print(f"Tuned RF saved → {out_path}")
    return best


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    paths: dict,
    n_iter: int = 20,
    cv: int = 3,
    random_state: int = 42,
    filename: str = "xgboost_tuned.joblib",
) -> XGBClassifier:
    """
    Tune XGBoost hyperparameters using RandomizedSearchCV.

    Returns
    -------
    Best fitted XGBClassifier.
    """
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    param_dist = {
        "n_estimators":    [200, 300, 500],
        "max_depth":       [3, 4, 5, 6],
        "learning_rate":   [0.01, 0.05, 0.1],
        "subsample":       [0.7, 0.8, 1.0],
        "colsample_bytree":[0.7, 0.8, 1.0],
        "gamma":           [0, 0.5, 1],
        "reg_alpha":       [0, 0.5, 1],
        "reg_lambda":      [1, 2, 3],
    }
    base = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        verbosity=0,
    )
    search = RandomizedSearchCV(
        base, param_dist,
        n_iter=n_iter, scoring="roc_auc", cv=cv,
        random_state=random_state, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"Best XGB params : {search.best_params_}")

    best = search.best_estimator_
    out_path = paths["models"] / filename
    joblib.dump(best, out_path)
    print(f"Tuned XGB saved → {out_path}")
    return best


# ═════════════════════════════════════════════════════════════════════════════
# 9. EVALUATION
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_model(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
) -> dict:
    """
    Print and return a full set of binary classification metrics.

    Metrics
    -------
    accuracy, balanced_accuracy, f1 (weighted), roc_auc, pr_auc,
    recall_class0, precision_class0

    Returns
    -------
    dict of metric name → value (for programmatic use).
    """
    metrics = {
        "model":              model_name,
        "accuracy":           accuracy_score(y_true, y_pred),
        "balanced_accuracy":  balanced_accuracy_score(y_true, y_pred),
        "f1_weighted":        f1_score(y_true, y_pred, average="weighted"),
        "roc_auc":            roc_auc_score(y_true, y_prob),
        "pr_auc":             average_precision_score(y_true, y_prob),
        "recall_class0":      recall_score(y_true, y_pred, pos_label=0),
        "precision_class0":   precision_score(y_true, y_pred, pos_label=0,
                                              zero_division=0),
    }
    print(f"\n{'─'*50}")
    print(f"  {model_name}")
    print(f"{'─'*50}")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k:<22}: {v:.4f}")
    print()
    print(classification_report(y_true, y_pred, digits=4))
    return metrics


def build_results_table(metrics_list: list) -> pd.DataFrame:
    """
    Convert a list of metric dicts into a sorted comparison DataFrame.

    Parameters
    ----------
    metrics_list : List of dicts returned by evaluate_model().

    Returns
    -------
    pd.DataFrame sorted by roc_auc descending.
    """
    return pd.DataFrame(metrics_list).sort_values("roc_auc", ascending=False)


def plot_confusion_matrices(
    models: dict,
    y_true: pd.Series,
    paths: dict,
    filename: str = "confusion_matrices.png",
) -> None:
    """
    Plot side-by-side confusion matrices for multiple models.

    Parameters
    ----------
    models : dict of {label: y_pred_array}
    y_true : Ground truth labels.
    paths  : Dict with 'figures' Path.
    """
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
        ax.set_title(name)

    plt.tight_layout()
    out_path = paths["figures"] / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Confusion matrices saved → {out_path}")
    plt.show()


# ═════════════════════════════════════════════════════════════════════════════
# 10. THRESHOLD OPTIMISATION
# ═════════════════════════════════════════════════════════════════════════════

def find_optimal_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    min_recall_class0: float = 0.85,
    threshold_range: tuple = (0.1, 0.9),
    n_steps: int = 50,
) -> tuple:
    """
    Find the threshold that maximises F1 (weighted) subject to a minimum
    recall constraint on the failure class (class 0).

    Parameters
    ----------
    min_recall_class0 : Minimum acceptable recall for class 0.
    threshold_range   : (low, high) search bounds.
    n_steps           : Number of thresholds to evaluate.

    Returns
    -------
    (best_threshold: float, results_df: pd.DataFrame)
    """
    thresholds = np.linspace(threshold_range[0], threshold_range[1], n_steps)
    rows = []

    for t in thresholds:
        y_pred_t = (y_prob > t).astype(int)
        rows.append({
            "threshold":   t,
            "recall_0":    recall_score(y_true, y_pred_t, pos_label=0,
                                        zero_division=0),
            "recall_1":    recall_score(y_true, y_pred_t, pos_label=1,
                                        zero_division=0),
            "precision_1": precision_score(y_true, y_pred_t, pos_label=1,
                                           zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred_t, average="weighted",
                                    zero_division=0),
        })

    results_df = pd.DataFrame(rows)
    candidates = results_df[results_df["recall_0"] >= min_recall_class0]

    if candidates.empty:
        print(f"Warning: no threshold achieves recall_0 >= {min_recall_class0}. "
              f"Returning threshold with max recall_0.")
        best_row = results_df.loc[results_df["recall_0"].idxmax()]
    else:
        best_row = candidates.loc[candidates["f1_weighted"].idxmax()]

    best_threshold = round(best_row["threshold"], 4)
    print(f"\nOptimal threshold : {best_threshold:.2f}")
    print(f"  recall_0        : {best_row['recall_0']:.4f}")
    print(f"  f1_weighted     : {best_row['f1_weighted']:.4f}")
    return best_threshold, results_df


def plot_threshold_tradeoff(
    y_true: pd.Series,
    y_prob: np.ndarray,
    paths: dict,
    optimal_threshold: Optional[float] = None,
    min_recall_class0: float = 0.70,
    filename: str = "threshold_tradeoff.png",
) -> None:
    """
    Plot F1 trade-off curves (class 0 vs class 1) across thresholds.

    Highlights the valid region where recall_0 >= min_recall_class0 and
    marks the optimal threshold if provided.
    """
    thresholds  = np.arange(0.30, 0.75, 0.02)
    f1_0, f1_1, recall_0 = [], [], []

    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp0  = ((pred == 0) & (y_true == 0)).sum()
        pp0  = max((pred == 0).sum(), 1)
        f1_0.append(f1_score(y_true, pred, pos_label=0, zero_division=0))
        f1_1.append(f1_score(y_true, pred, pos_label=1, zero_division=0))
        recall_0.append(tp0 / (y_true == 0).sum())

    f1_0_arr     = np.array(f1_0)
    f1_1_arr     = np.array(f1_1)
    recall_0_arr = np.array(recall_0)
    valid_mask   = recall_0_arr >= min_recall_class0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, f1_0_arr, label="F1 (class 0 — failures)",   color="#E24B4A", linewidth=2.5)
    ax.plot(thresholds, f1_1_arr, label="F1 (class 1 — met target)", color="#378ADD", linewidth=2.5)
    ax.fill_between(thresholds, f1_0_arr, f1_1_arr,
                    where=valid_mask, alpha=0.08, color="#1D9E75",
                    label=f"Valid region (recall_0 ≥ {min_recall_class0})")

    if optimal_threshold is not None:
        opt_idx = np.argmin(np.abs(thresholds - optimal_threshold))
        ax.axvline(optimal_threshold, color="black", linewidth=1.5, linestyle="--")
        ax.scatter([optimal_threshold, optimal_threshold],
                   [f1_0_arr[opt_idx], f1_1_arr[opt_idx]],
                   color=["#E24B4A", "#378ADD"], s=80, zorder=5)
        ax.annotate(f"F1_0 = {f1_0_arr[opt_idx]:.3f}",
                    xy=(optimal_threshold, f1_0_arr[opt_idx]),
                    xytext=(optimal_threshold + 0.02, f1_0_arr[opt_idx] - 0.03),
                    fontsize=9, color="#E24B4A")
        ax.annotate(f"F1_1 = {f1_1_arr[opt_idx]:.3f}",
                    xy=(optimal_threshold, f1_1_arr[opt_idx]),
                    xytext=(optimal_threshold + 0.02, f1_1_arr[opt_idx] + 0.01),
                    fontsize=9, color="#378ADD")

    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1 Score")
    ax.set_title(f"F1 Trade-off — optimal threshold = {optimal_threshold}")
    ax.set_xlim(0.30, 0.74)
    ax.set_ylim(0.40, 1.00)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    plt.tight_layout()

    out_path = paths["figures"] / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Threshold plot saved → {out_path}")
    plt.show()


# ═════════════════════════════════════════════════════════════════════════════
# 11. SHAP EXPLAINABILITY
# ═════════════════════════════════════════════════════════════════════════════

def run_shap_analysis(
    model,
    X_train: pd.DataFrame,
    paths: dict,
    sample_size: int = 500,
    dependence_features: Optional[list] = None,
) -> tuple:
    """
    Compute SHAP values and generate beeswarm, bar, and dependence plots.

    Parameters
    ----------
    model              : Fitted tree-based model (RF or XGBoost).
    X_train            : Encoded training features.
    paths              : Dict with 'figures' Path.
    sample_size        : Number of training observations for SHAP.
    dependence_features: Features for dependence plots.
                         Defaults to ['incentive_per_worker', 'idle_rate'].

    Returns
    -------
    (shap_values_class1, X_sample)
    """
    if dependence_features is None:
        dependence_features = ["incentive_per_worker", "idle_rate"]

    X_sample  = X_train.sample(n=min(sample_size, len(X_train)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)

    # Handle format differences across SHAP versions
    if isinstance(shap_vals, list):
        shap_class1 = shap_vals[1]
    else:
        arr = np.array(shap_vals)
        shap_class1 = arr[:, :, 1] if arr.ndim == 3 else arr

    print(f"SHAP values shape : {shap_class1.shape}")

    def _save(name):
        out = paths["figures"] / name
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"SHAP plot saved → {out}")

    # Beeswarm
    shap.summary_plot(shap_class1, X_sample,
                      feature_names=X_sample.columns, show=False)
    _save("shap_summary_clean.png")
    plt.show()

    # Bar
    shap.summary_plot(shap_class1, X_sample,
                      feature_names=X_sample.columns,
                      plot_type="bar", show=False)
    _save("shap_bar_plot.png")
    plt.show()

    # Dependence plots
    for feat in dependence_features:
        # Match encoded column name (may have prefix after get_dummies)
        col = next((c for c in X_sample.columns if feat in c), None)
        if col is None:
            print(f"Warning: '{feat}' not found in encoded columns. Skipping.")
            continue
        shap.dependence_plot(col, shap_class1, X_sample,
                             feature_names=X_sample.columns, show=False)
        slug = feat.replace("/", "_").replace(" ", "_")
        _save(f"shap_dependence_{slug}_clean.png")
        plt.show()

    return shap_class1, X_sample


# ═════════════════════════════════════════════════════════════════════════════
# 12. EDA HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def plot_productivity_over_time(data: pd.DataFrame, paths: dict) -> None:
    """Plot daily average productivity and target achievement rate."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    daily_prod = data.groupby("date")["actual_productivity"].mean().reset_index()
    sns.lineplot(data=daily_prod, x="date", y="actual_productivity", ax=axes[0])
    axes[0].set_title("Average Productivity Over Time")
    axes[0].set_ylabel("Actual Productivity")

    daily_target = data.groupby("date")["met_target"].mean().reset_index()
    sns.lineplot(data=daily_target, x="date", y="met_target", ax=axes[1])
    axes[1].set_title("Target Achievement Rate Over Time")
    axes[1].set_ylabel("Proportion Meeting Target")

    plt.tight_layout()
    out = paths["figures"] / "productivity_over_time.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Time series plot saved → {out}")
    plt.show()


def compare_worst_best_days(data: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Aggregate by date and compare average operational features
    on the n worst vs n best days by target achievement rate.

    Returns
    -------
    pd.DataFrame with columns [Worst Avg, Best Avg, Difference, Pct Change (%)].
    """
    df_time = (
        data.groupby("date")
        .agg(
            target_rate=("met_target", "mean"),
            avg_idle_rate=("idle_rate", "mean"),
            avg_incentive=("incentive_per_worker", "mean"),
            avg_wip=("wip_per_worker", "mean"),
            avg_overtime=("overtime_per_worker", "mean"),
        )
        .reset_index()
    )

    worst = df_time.nsmallest(n, "target_rate")
    best  = df_time.nlargest(n, "target_rate")

    comparison = pd.DataFrame({
        "Worst Avg": worst.mean(numeric_only=True),
        "Best Avg":  best.mean(numeric_only=True),
    })
    comparison["Difference"]  = comparison["Best Avg"] - comparison["Worst Avg"]
    comparison["Pct Change (%)"] = np.where(
        comparison["Worst Avg"] != 0,
        (comparison["Difference"] / comparison["Worst Avg"]) * 100,
        np.nan,
    ).round(2)
    return comparison.sort_values("Pct Change (%)", ascending=False)


# ═════════════════════════════════════════════════════════════════════════════
# 13. INFERENCE — load a saved model and predict on new data
# ═════════════════════════════════════════════════════════════════════════════

def load_model(model_path: str):
    """Load a joblib-serialised model from disk."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(
    model,
    raw_df: pd.DataFrame,
    metadata_path: str,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """
    Apply a saved model to new raw data.

    The function replicates the same feature engineering and encoding used
    during training, using the metadata file to align columns correctly.

    Parameters
    ----------
    model         : Loaded sklearn/XGBoost model.
    raw_df        : Raw dataframe (same schema as training data).
    metadata_path : Path to model_metadata.json.
    threshold     : Decision threshold (default 0.5).

    Returns
    -------
    pd.DataFrame with columns: [probability, prediction]
    """
    with open(metadata_path) as f:
        meta = json.load(f)

    model_features   = meta["model_features"]
    encoded_features = meta["encoded_feature_names"]

    # Apply the same feature engineering
    data = clean_data(raw_df)
    data = engineer_features(data)

    X = data[model_features].copy()
    X_enc = pd.get_dummies(X, drop_first=True)
    X_enc = X_enc.reindex(columns=encoded_features, fill_value=0)

    prob = model.predict_proba(X_enc)[:, 1]
    pred = (prob >= threshold).astype(int)

    return pd.DataFrame({"probability": prob, "prediction": pred}, index=raw_df.index)


# ═════════════════════════════════════════════════════════════════════════════
# 14. FULL PIPELINE ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def run_full_pipeline(config_path: str = "config.yaml") -> dict:
    """
    Execute the complete ML pipeline end-to-end.

    Steps
    -----
    1  Load config and setup paths
    2  Load raw data
    3  Clean data
    4  Engineer features
    5  Compute VIF
    6  Temporal train/test split
    7  Encode features
    8  Train RF baseline + XGBoost baseline
    9  Tune RF (RandomizedSearchCV + TimeSeriesSplit)
    10 Evaluate all models
    11 Find failure-optimised threshold
    12 SHAP analysis on best model

    Returns
    -------
    dict with keys: models, metrics, results_table, best_threshold
    """
    print("=" * 60)
    print("  GARMENT PRODUCTIVITY — FULL PIPELINE")
    print("=" * 60)

    # ── 1. Config ────────────────────────────────────────────────────────────
    config = load_config(config_path)
    paths  = setup_paths(config)

    model_features = config["features"]["model_features"]
    vif_features   = config["features"]["vif_features"]
    target_col     = config["features"]["target_col"]
    train_ratio    = config["split"]["train_ratio"]

    rf_cfg  = config.get("random_forest", {})
    xgb_cfg = config.get("xgboost", {})
    thr_cfg = config.get("threshold", {})
    shap_cfg= config.get("shap", {})

    # ── 2. Load ──────────────────────────────────────────────────────────────
    print("\n[1/9] Loading data...")
    df = load_data(config)

    # ── 3. Clean ─────────────────────────────────────────────────────────────
    print("\n[2/9] Cleaning data...")
    data = clean_data(df)

    # ── 4. Engineer ──────────────────────────────────────────────────────────
    print("\n[3/9] Engineering features...")
    data = engineer_features(data)

    # ── 5. VIF ───────────────────────────────────────────────────────────────
    print("\n[4/9] Computing VIF...")
    vif_df = compute_vif(data, vif_features)
    print(vif_df.to_string(index=False))

    # ── 6. EDA ───────────────────────────────────────────────────────────────
    print("\n[5/9] EDA plots...")
    plot_productivity_over_time(data, paths)
    comparison = compare_worst_best_days(data)
    print(comparison.to_string())

    # ── 7. Split + Encode ────────────────────────────────────────────────────
    print("\n[6/9] Splitting and encoding...")
    X_train, X_test, y_train, y_test, _, _ = temporal_split(
        data, model_features, target_col, train_ratio
    )
    X_train_enc, X_test_enc = encode_features(
        X_train, X_test, paths, target_col, model_features
    )

    # ── 8. Train ─────────────────────────────────────────────────────────────
    print("\n[7/9] Training models...")
    rf_model = train_random_forest(
        X_train_enc, y_train, paths,
        n_estimators    = rf_cfg.get("n_estimators", 300),
        min_samples_leaf= rf_cfg.get("min_samples_leaf", 3),
        class_weight    = rf_cfg.get("class_weight", "balanced"),
        random_state    = rf_cfg.get("random_state", 42),
    )
    xgb_model = train_xgboost(
        X_train_enc, y_train, paths,
        n_estimators    = xgb_cfg.get("n_estimators", 300),
        max_depth       = xgb_cfg.get("max_depth", 4),
        learning_rate   = xgb_cfg.get("learning_rate", 0.05),
        subsample       = xgb_cfg.get("subsample", 0.8),
        colsample_bytree= xgb_cfg.get("colsample_bytree", 0.8),
        random_state    = xgb_cfg.get("random_state", 42),
    )
    rf_tuned = tune_random_forest(
        X_train_enc, y_train, paths,
        random_state=rf_cfg.get("random_state", 42),
    )

    # ── 9. Evaluate ──────────────────────────────────────────────────────────
    print("\n[8/9] Evaluating models...")
    all_metrics = []

    for name, model in [
        ("RF Baseline",  rf_model),
        ("XGBoost",      xgb_model),
        ("RF Tuned",     rf_tuned),
    ]:
        pred = model.predict(X_test_enc)
        prob = model.predict_proba(X_test_enc)[:, 1]
        all_metrics.append(evaluate_model(y_test, pred, prob, name))

    results_table = build_results_table(all_metrics)
    print("\nModel comparison:")
    print(results_table.to_string(index=False))

    plot_confusion_matrices(
        {
            "RF Baseline": rf_model.predict(X_test_enc),
            "XGBoost":     xgb_model.predict(X_test_enc),
            "RF Tuned":    rf_tuned.predict(X_test_enc),
        },
        y_test, paths,
    )

    # ── 10. Threshold ────────────────────────────────────────────────────────
    rf_prob = rf_model.predict_proba(X_test_enc)[:, 1]
    best_threshold, thr_df = find_optimal_threshold(
        y_test, rf_prob,
        min_recall_class0=thr_cfg.get("min_recall_class0", 0.85),
    )
    plot_threshold_tradeoff(
        y_test, rf_prob, paths,
        optimal_threshold=best_threshold,
        min_recall_class0=0.70,
    )

    # Evaluate failure-optimised model
    rf_pred_opt = (rf_prob >= best_threshold).astype(int)
    opt_metrics = evaluate_model(
        y_test, rf_pred_opt, rf_prob,
        f"RF Failure-Optimized (thr={best_threshold:.2f})"
    )
    all_metrics.append(opt_metrics)

    # ── 11. SHAP ─────────────────────────────────────────────────────────────
    print("\n[9/9] SHAP analysis...")
    run_shap_analysis(
        rf_model, X_train_enc, paths,
        sample_size=shap_cfg.get("sample_size", 500),
    )

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)

    return {
        "models": {
            "rf_baseline": rf_model,
            "xgboost":     xgb_model,
            "rf_tuned":    rf_tuned,
        },
        "metrics":       all_metrics,
        "results_table": build_results_table(all_metrics),
        "best_threshold":best_threshold,
        "X_test_enc":    X_test_enc,
        "y_test":        y_test,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 15. CLI ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Garment productivity ML pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    args = parser.parse_args()
    run_full_pipeline(config_path=args.config)
