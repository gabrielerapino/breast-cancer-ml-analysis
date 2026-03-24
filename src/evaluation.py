"""
evaluation.py
-------------
Utility functions for model evaluation, metrics computation,
and plot generation for the Breast Cancer Wisconsin Diagnostic ML analysis.

Author: Gabriele Rapino
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

PLOT_STYLE = "seaborn-v0_8-whitegrid"


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Compute standard binary classification metrics.

    Parameters
    ----------
    y_true : array-like  — true labels (0/1)
    y_pred : array-like  — predicted labels (0/1)
    y_prob : array-like, optional — predicted probabilities for positive class

    Returns
    -------
    dict with keys: Accuracy, Precision, Recall, F1, ROC-AUC
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan,
    }
    return metrics


def build_metrics_table(results: dict) -> pd.DataFrame:
    """
    Build a formatted metrics DataFrame from a dict of {model_name: metrics_dict}.

    Parameters
    ----------
    results : dict  — {model_name: {metric_name: value, ...}, ...}

    Returns
    -------
    pd.DataFrame with models as rows and metrics as columns, values rounded to 4dp.
    """
    df = pd.DataFrame(results).T
    return df.round(4)


def plot_confusion_matrix(
    y_true,
    y_pred,
    model_name: str,
    save_path: str = None,
    class_names: list = None,
):
    """
    Plot and optionally save a confusion matrix heatmap.
    """
    if class_names is None:
        class_names = ["Benign (0)", "Malignant (1)"]
    cm = confusion_matrix(y_true, y_pred)
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_roc_curves(models_probs: dict, y_true, save_path: str = None):
    """
    Plot ROC curves for multiple models on a single axes.

    Parameters
    ----------
    models_probs : dict  — {model_name: y_prob_array}
    y_true : array-like
    save_path : str, optional
    """
    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, y_prob in models_probs.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_precision_recall_curve(y_true, y_prob, model_name: str, save_path: str = None):
    """
    Plot precision-recall curve for a single model.
    """
    plt.style.use(PLOT_STYLE)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, lw=2, color="steelblue")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {model_name}")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_threshold_analysis(y_true, y_prob, model_name: str, save_path: str = None):
    """
    Plot Precision and Recall as functions of classification threshold.
    """
    plt.style.use(PLOT_STYLE)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns one extra value; align arrays
    thresholds_full = np.append(thresholds, 1.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds_full, precision, lw=2, label="Precision", color="darkorange")
    ax.plot(thresholds_full, recall, lw=2, label="Recall", color="steelblue")
    ax.axvline(x=0.3, color="red", linestyle="--", lw=1.5, label="Screening threshold (0.3)")
    ax.axvline(x=0.5, color="green", linestyle="--", lw=1.5, label="Default threshold (0.5)")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Precision & Recall vs Threshold — {model_name}")
    ax.legend()
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
