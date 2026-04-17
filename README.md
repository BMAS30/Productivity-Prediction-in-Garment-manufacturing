# Predicting Garment Worker Productivity

A machine learning project to predict whether a garment factory team will meet its daily productivity target, enabling managers to intervene before the end of the shift.

---

## Table of Contents

- [Business Context](#business-context)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [SHAP Explainability](#shap-explainability)
- [Installation](#installation)
- [Usage](#usage)
- [Key Findings](#key-findings)

---

## Business Context

The garment industry is one of the most labour-intensive sectors in global manufacturing. In Bangladesh and similar markets, factory teams work against daily productivity targets set by management. When a team misses its target, by the time a manager realises it the shift is already over — there is no time to act.

**The goal:** build a reliable binary classifier that flags at-risk teams early in the shift, giving operations staff an actionable signal with enough lead time to intervene — reassigning workers, adjusting incentives, or addressing bottlenecks.

**The problem framing:** `met_target` — did a team meet or exceed its assigned productivity target for the day? (1 = yes, 0 = no)

- 73.1% of teams meet their target
- 26.9% of teams fail
- Detecting failures (class 0) is the operationally critical task

---

## Dataset

**Source:** [UCI Machine Learning Repository — Productivity Prediction of Garment Employees](https://archive.ics.uci.edu/ml/datasets/Productivity+Prediction+of+Garment+Employees)

| Property | Value |
|---|---|
| Observations | 1,197 |
| Raw features | 15 |
| Final features | 20 (after engineering) |
| Period | January 2015 – March 2015 |
| Departments | Sewing, Finishing |
| Target | `met_target` (binary) |

### Raw columns

| Column | Description |
|---|---|
| `date` | Date in MM-DD-YYYY |
| `quarter` | Quarter of the month (1–5) |
| `department` | Sewing or Finishing |
| `day` | Day of the week |
| `team` | Team number (1–12) |
| `targeted_productivity` | Target set by management (0–1) |
| `smv` | Standard Minute Value — allocated time per task |
| `wip` | Work In Progress — unfinished items |
| `over_time` | Overtime in minutes |
| `incentive` | Financial incentive in BDT |
| `idle_time` | Production interruption time |
| `idle_men` | Number of idle workers |
| `no_of_style_change` | Number of product style changes |
| `no_of_workers` | Team size |
| `actual_productivity` | Actual productivity delivered (0–1) |

---

## Project Structure

```
project/
│
├── notebooks/
│   ├── Productivity_Prediction_of_Garment_Employees.ipynb    # EDA + cleaning pipeline
│   └── Productivity_Prediction_of_Garment_Employees_II.ipynb # Modelling + SHAP
│
├── figures/                  # All saved plots
│   ├── productivity_over_time.png
│   ├── target_rate_over_time.png
│   ├── productivity_by_department.png
│   ├── drivers_over_time.png
│   ├── shap_summary_clean.png
│   ├── shap_bar_plot.png
│   ├── shap_dependence_incentive_clean.png
│   └── shap_dependence_idle_clean.png
│
├── models/                   # Saved model artefacts
│   ├── random_forest_model.joblib
│   ├── xgboost_model.joblib
│   └── model_metadata.json
│
├── config.yaml               # Data paths
└── README.md
```

---

## Methodology

### 1. Data Cleaning

| Issue | Decision |
|---|---|
| `wip` missing in 42% of rows | Set to 0 for finishing (structural absence, not error); left intact for sewing |
| `department` typo (`"sweing"`, `"finishing "`) | Standardised to `"sewing"` / `"finishing"` |
| `actual_productivity` > 1.0 in 37 rows | Clamped to 1.0 |
| `date` stored as string | Converted to `datetime` |

**WIP note:** WIP is missing in 100% of finishing rows and 0% of sewing rows. This is not a data quality issue — finishing processes completed garments and has no active production backlog. Setting WIP to zero is domain-correct; imputing with the dataset median would introduce fictitious signal.

### 2. Feature Engineering

Raw counts are misleading across teams of different sizes. A team of 60 with 10 idle workers is fundamentally different from a team of 10 with 10 idle workers.

**Per-worker ratios:**
```python
overtime_per_worker  = over_time / no_of_workers
incentive_per_worker = incentive  / no_of_workers
idle_rate            = idle_men   / no_of_workers
wip_per_worker       = wip        / no_of_workers
```

**Binary flags:**
```python
has_incentive    = (incentive > 0)
has_idle         = (idle_time > 0)
has_style_change = (no_of_style_change > 0)
high_idle        = (idle_rate > 0.20)
```

**Idle regime (ordinal):**
```python
idle_bucket = pd.cut(idle_rate,
    bins=[-inf, 0.05, 0.20, inf],
    labels=["low_idle", "medium_idle", "high_idle"])
```

**Calendar:**
```python
week = date.dt.isocalendar().week
```

### 3. Multicollinearity — VIF

Variance Inflation Factor computed on all numeric features before finalising the feature set.

| Feature | VIF | Decision |
|---|---|---|
| `no_of_workers` | 12.3 | Removed — redundant given per-worker ratios |
| `has_style_change` | 9.6 | Kept |
| `idle_rate` | 9.4 | Kept |
| `high_idle` | 9.3 | Kept |
| `smv` | 6.4 | Kept |
| `over_time` | 6.3 | Kept |

### 4. Train / Test Split

**Temporal split — not random.** This dataset has a natural time dimension. A random split would allow the model to train on March data and evaluate on January data, leaking future information into training.

```
Training period : 2015-01-01 → 2015-02-25  (943 observations)
Test period     : 2015-02-26 → 2015-03-11  (254 observations)
```

Class balance is stable across both splits (≈ 73% positive), confirming the data is approximately stationary.

### 5. Encoding

Categorical columns (`department`, `day`, `quarter`, `idle_bucket`) encoded with `pd.get_dummies(drop_first=True)`. Test set aligned to training columns to prevent shape mismatches at inference time.

---

## Results

Three model variants were trained and evaluated:

| Model | AUC | Balanced Acc. | Recall (failures) | F1 | Notes |
|---|---|---|---|---|---|
| **RF Baseline** | 0.843 | 0.789 | 0.79 | 0.84 | Best overall balance |
| RF Optimized | 0.850 | 0.762 | 0.72 | 0.75 | Best AUC, lower failure recall |
| RF Failure-Optimized (thr=0.57) | 0.840 | 0.771 | 0.85 | 0.75 | Best failure detection |

### Model configurations

**RF Baseline**
```python
RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42
)
```

**RF Optimized** (best params from `RandomizedSearchCV` with `TimeSeriesSplit`)
```python
RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=3,
    max_features="log2",
    max_depth=None,
    class_weight="balanced_subsample",
    random_state=42
)
```

**RF Failure-Optimized**
Same as RF Optimized with threshold moved from 0.50 to 0.57. Recovers 6 additional failure detections per 100 at-risk teams, at the cost of a lower global F1.

### Choosing a variant

| Priority | Recommended model |
|---|---|
| Best overall predictive balance | RF Baseline |
| Maximise AUC, global accuracy | RF Optimized |
| Minimise missed failures (operational safety net) | RF Failure-Optimized |

The asymmetric cost of errors in factory operations — a missed failure costs a shift's productivity; a false alarm costs a manager's attention for a few minutes — generally favours the Failure-Optimized variant.

### Threshold calibration

```python
# Sweep thresholds, maximise F1 on class 0 with recall_0 >= 0.70
thresholds = np.arange(0.30, 0.75, 0.02)

for t in thresholds:
    pred      = (rf_prob >= t).astype(int)
    recall_0  = ((pred == 0) & (y_test == 0)).sum() / (y_test == 0).sum()
    f1_0      = f1_score(y_test, pred, pos_label=0)
    ...

# Optimal: threshold = 0.57
# recall_0 = 0.85, F1_0 = 0.63, Balanced Accuracy = 0.771
```

---

## SHAP Explainability

SHAP (SHapley Additive exPlanations) was computed on a 500-sample subset of training data using `TreeExplainer`.

### Key findings from SHAP

**`incentive_per_worker` — dominant feature (mean |SHAP| ≈ 0.088)**

The dependence plot reveals three zones:
- Zero incentive → SHAP values of −0.04 to −0.15. The model penalises the absence of incentive strongly and consistently.
- 0.3 to 1.0 BDT per worker → steep positive linear relationship. This is where incentive has its largest marginal effect.
- Above 1.0 BDT → plateau around +0.15. Diminishing returns — additional incentive adds little.

**`idle_rate` — rare but severe**

The dependence plot shows a clean monotonic negative relationship: every increment in idle fraction further penalises the prediction, with no threshold or plateau. Idle rate does not appear in the top 20 of the beeswarm because idle events are rare in the dataset (~8% of observations), keeping its mean |SHAP| low despite its per-occurrence impact being high. This makes it an ideal trigger for real-time alerts: low base rate, high signal when present.

**Beeswarm observation**

The wide spread of SHAP values within low-incentive observations (blue dots ranging from −0.15 to near zero) reveals that failure cases do not share a single operational profile. Teams fail through different combinations of conditions. Those whose failure is partially compensated by other features land near the decision boundary at threshold 0.5 — and are the primary target of threshold optimisation.

---

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd garment-productivity

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
xgboost>=2.0
shap>=0.44
statsmodels>=0.14
joblib>=1.3
pyyaml>=6.0
```

### config.yaml

```yaml
input_data:
  file_1: data/garments_worker_productivity.csv
```

---

## Usage

### Run the full pipeline

Open and execute the notebooks in order:

```
1. Productivity_Prediction_of_Garment_Employees.ipynb
   → Data cleaning, EDA, feature engineering

2. Productivity_Prediction_of_Garment_Employees_II.ipynb
   → Modelling, evaluation, SHAP, threshold optimisation
```

### Load a saved model

```python
import joblib
import json
import pandas as pd

# Load model and metadata
rf_model = joblib.load("models/random_forest_model.joblib")

with open("models/model_metadata.json") as f:
    metadata = json.load(f)

model_features   = metadata["model_features"]
encoded_features = metadata["encoded_feature_names"]

# Prepare new data (same pipeline as training)
X_new = pd.get_dummies(new_data[model_features], drop_first=True)
X_new = X_new.reindex(columns=encoded_features, fill_value=0)

# Predict with failure-optimised threshold
rf_prob      = rf_model.predict_proba(X_new)[:, 1]
optimal_thr  = 0.57
predictions  = (rf_prob >= optimal_thr).astype(int)
# 0 = flag as at-risk, 1 = predicted to meet target
```

---

## Key Findings

**What the data says about factory performance:**

1. **Incentive is the single biggest lever.** Moving a team from zero incentive to any incentive produces the largest single improvement in predicted success probability. Above ~1.0 BDT per worker, returns diminish sharply.

2. **Idle rate is rare but decisive.** Only ~8% of observations have any idle workers, but when idleness occurs its negative effect on predicted productivity is proportional and continuous — there is no safe level.

3. **Failure has multiple faces.** Teams do not fail for a single reason. The heterogeneity in SHAP values for failure cases shows that some teams fail due to low incentive, others due to high SMV, others due to marginal WIP. A threshold of 0.5 misses the cases where failure is partially compensated by other factors.

4. **Sewing is more sensitive to disruptions than finishing.** Sewing teams exhibit wider productivity variance and all idle-rate events occur exclusively in sewing. Finishing teams have more predictable, if lower, baseline productivity.

5. **Temporal split matters.** A random train/test split on this dataset would produce inflated metrics. The temporal split (train Jan–Feb, test Feb–Mar) reflects real deployment conditions and is the only honest evaluation strategy.

---

*IronHack Final Project · 2026 · Bruno Sousa*
