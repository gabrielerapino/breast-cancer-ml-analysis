"""
run_analysis.py
---------------
Full ML analysis pipeline for the Breast Cancer Wisconsin Diagnostic dataset.
This script mirrors the notebook logic and is used to verify correctness
before converting to notebook format.

Author: Gabriele Rapino
"""

import os
import sys
import warnings
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, precision_recall_curve,
)

warnings.filterwarnings("ignore")

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import load_data, encode_target, split_features_target, get_train_test_split, fit_scaler, apply_scaler
from evaluation import compute_metrics, build_metrics_table, plot_confusion_matrix, plot_roc_curves, plot_precision_recall_curve, plot_threshold_analysis

RANDOM_STATE = 42
BASE_DIR = "/home/gabriele/cancer-research/breast-cancer-ml-analysis-2"
INPUT_PATH = os.path.join(BASE_DIR, "input", "wdbc.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
PLOT_STYLE = "seaborn-v0_8-whitegrid"

plt.style.use(PLOT_STYLE)

# ─── 1. LOAD & PREPARE DATA ────────────────────────────────────────────────
df_raw = load_data(INPUT_PATH, id_cols=["id"])
df = encode_target(df_raw, target_col="diagnosis")
X, y = split_features_target(df, target_col="diagnosis")
feature_names = X.columns.tolist()

print(f"Dataset shape: {df.shape}")
print(f"Class distribution:\n{y.value_counts()}")
print(f"Class balance: {y.mean():.3f} malignant")

X_train, X_test, y_train, y_test = get_train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
scaler = fit_scaler(X_train)
X_train_sc = apply_scaler(scaler, X_train)
X_test_sc = apply_scaler(scaler, X_test)

print(f"Train size: {X_train_sc.shape}, Test size: {X_test_sc.shape}")

# ─── 2. EDA PLOTS ──────────────────────────────────────────────────────────

# Class distribution
plt.style.use(PLOT_STYLE)
fig, ax = plt.subplots(figsize=(5, 4))
counts = y.value_counts()
ax.bar(["Benign (0)", "Malignant (1)"], [counts[0], counts[1]], color=["steelblue", "tomato"])
ax.set_title("Class Distribution")
ax.set_ylabel("Count")
for i, v in enumerate([counts[0], counts[1]]):
    ax.text(i, v + 3, str(v), ha="center", fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "class_distribution.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved class_distribution.png")

# Feature distributions (first 6 mean features)
mean_features = [c for c in feature_names if c.endswith("_mean")][:6]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, feat in enumerate(mean_features):
    for label, color, name in [(0, "steelblue", "Benign"), (1, "tomato", "Malignant")]:
        axes[i].hist(df[df["diagnosis"] == label][feat], bins=30, alpha=0.6, color=color, label=name, density=True)
    axes[i].set_title(feat)
    axes[i].legend()
plt.suptitle("Feature Distributions by Class (Mean Features)", fontsize=13, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "feature_distributions.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved feature_distributions.png")

# Correlation heatmap
fig, ax = plt.subplots(figsize=(16, 13))
corr = df[feature_names].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, annot=False,
            linewidths=0.5, ax=ax, vmin=-1, vmax=1)
ax.set_title("Feature Correlation Heatmap", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved correlation_heatmap.png")

# Pairplot of top 4 features
top4 = ["radius_mean", "texture_mean", "concave points_mean", "area_mean"]
pair_df = df[top4 + ["diagnosis"]].copy()
pair_df["diagnosis"] = pair_df["diagnosis"].map({0: "Benign", 1: "Malignant"})
g = sns.pairplot(pair_df, hue="diagnosis", palette={"Benign": "steelblue", "Malignant": "tomato"},
                 plot_kws={"alpha": 0.5}, diag_kind="hist")
g.fig.suptitle("Pairplot of Top 4 Features", y=1.02, fontsize=13)
g.fig.savefig(os.path.join(PLOTS_DIR, "pairplot_top_features.png"), dpi=150, bbox_inches="tight")
plt.close(g.fig)
print("Saved pairplot_top_features.png")

# ─── 3. BASELINE MODELS ────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
}

baseline_results = {}
baseline_preds = {}
baseline_probs = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_prob)
    baseline_results[name] = metrics
    baseline_preds[name] = y_pred
    baseline_probs[name] = y_prob
    print(f"{name}: {metrics}")

baseline_df = build_metrics_table(baseline_results)
print("\nBaseline Results:")
print(baseline_df)

# ─── 4. HYPERPARAMETER TUNING (top 2: Random Forest & Gradient Boosting) ──

# Random Forest tuning
rf_param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
}
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    rf_param_grid, cv=5, scoring="roc_auc", n_jobs=-1
)
rf_grid.fit(X_train_sc, y_train)
print(f"\nBest RF params: {rf_grid.best_params_}")
print(f"Best RF CV AUC: {rf_grid.best_score_:.4f}")

# Gradient Boosting tuning
gb_param_grid = {
    "n_estimators": [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
}
gb_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=RANDOM_STATE),
    gb_param_grid, cv=5, scoring="roc_auc", n_jobs=-1
)
gb_grid.fit(X_train_sc, y_train)
print(f"\nBest GB params: {gb_grid.best_params_}")
print(f"Best GB CV AUC: {gb_grid.best_score_:.4f}")

# Evaluate tuned models
tuned_models = {
    "Random Forest (Tuned)": rf_grid.best_estimator_,
    "Gradient Boosting (Tuned)": gb_grid.best_estimator_,
}

tuned_results = {}
tuned_preds = {}
tuned_probs = {}

for name, model in tuned_models.items():
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_prob)
    tuned_results[name] = metrics
    tuned_preds[name] = y_pred
    tuned_probs[name] = y_prob
    print(f"{name}: {metrics}")

# All results combined
all_results = {**baseline_results, **tuned_results}
all_preds = {**baseline_preds, **tuned_preds}
all_probs = {**baseline_probs, **tuned_probs}
all_df = build_metrics_table(all_results)
print("\nAll Results:")
print(all_df)

# ─── 5. SELECT BEST MODEL ──────────────────────────────────────────────────
best_model_name = all_df["ROC-AUC"].idxmax()
print(f"\nBest model: {best_model_name}")

# Map to actual model object
model_obj_map = {
    "Logistic Regression": models["Logistic Regression"],
    "Decision Tree": models["Decision Tree"],
    "Random Forest": models["Random Forest"],
    "Gradient Boosting": models["Gradient Boosting"],
    "Random Forest (Tuned)": rf_grid.best_estimator_,
    "Gradient Boosting (Tuned)": gb_grid.best_estimator_,
}
best_model = model_obj_map[best_model_name]
best_probs = all_probs[best_model_name]
best_preds = all_preds[best_model_name]

# Save best model
with open(os.path.join(MODELS_DIR, "best_model.pkl"), "wb") as f:
    pickle.dump(best_model, f)
print(f"Saved best_model.pkl ({best_model_name})")

# ─── 6. EVALUATION PLOTS ───────────────────────────────────────────────────

# Confusion matrices for all models
for name in all_results.keys():
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plot_confusion_matrix(
        y_test, all_preds[name], model_name=name,
        save_path=os.path.join(PLOTS_DIR, f"confusion_matrix_{safe_name}.png")
    )
    plt.close("all")
print("Saved confusion matrix plots")

# ROC curves
plot_roc_curves(all_probs, y_test, save_path=os.path.join(PLOTS_DIR, "roc_curves.png"))
plt.close("all")
print("Saved roc_curves.png")

# ─── 7. THRESHOLD ANALYSIS ─────────────────────────────────────────────────

plot_precision_recall_curve(
    y_test, best_probs, model_name=best_model_name,
    save_path=os.path.join(PLOTS_DIR, "precision_recall_curve.png")
)
plt.close("all")

plot_threshold_analysis(
    y_test, best_probs, model_name=best_model_name,
    save_path=os.path.join(PLOTS_DIR, "threshold_analysis.png")
)
plt.close("all")
print("Saved threshold analysis plots")

# Confusion matrix at clinical threshold (0.3 for screening)
clinical_threshold = 0.3
best_preds_clinical = (best_probs >= clinical_threshold).astype(int)
plot_confusion_matrix(
    y_test, best_preds_clinical,
    model_name=f"{best_model_name} (threshold=0.3)",
    save_path=os.path.join(PLOTS_DIR, "confusion_matrix_clinical_threshold.png")
)
plt.close("all")

metrics_clinical = compute_metrics(y_test, best_preds_clinical, best_probs)
print(f"Clinical threshold metrics: {metrics_clinical}")

# ─── 8. INTERPRETABILITY (SHAP) ────────────────────────────────────────────

# Determine model type for SHAP
if "Gradient Boosting" in best_model_name or "Random Forest" in best_model_name:
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test_sc)
    # For binary classification, TreeExplainer may return list; take class 1
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values
else:
    explainer = shap.LinearExplainer(best_model, X_train_sc, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_test_sc)
    sv = shap_values

# SHAP summary plot (beeswarm)
plt.figure(figsize=(10, 8))
shap.summary_plot(sv, X_test_sc, feature_names=feature_names, show=False)
plt.title(f"SHAP Summary Plot — {best_model_name}", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_summary.png"), dpi=150, bbox_inches="tight")
plt.close("all")
print("Saved shap_summary.png")

# SHAP bar plot (mean absolute SHAP)
plt.figure(figsize=(9, 7))
shap.summary_plot(sv, X_test_sc, feature_names=feature_names, plot_type="bar", show=False)
plt.title(f"SHAP Feature Importance (Mean |SHAP|) — {best_model_name}", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "shap_bar.png"), dpi=150, bbox_inches="tight")
plt.close("all")
print("Saved shap_bar.png")

# ─── 9. PRINT FINAL TABLE ──────────────────────────────────────────────────
print("\n=== FINAL METRICS TABLE ===")
print(all_df.to_string())

print("\nAnalysis complete. All outputs saved.")

# Save results for README generation
all_df.to_csv(os.path.join(BASE_DIR, "outputs", "metrics_table.csv"))
print("Saved metrics_table.csv")
