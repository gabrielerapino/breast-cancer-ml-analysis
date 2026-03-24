# Breast Cancer Wisconsin Diagnostic — ML Analysis

**Author:** Gabriele Rapino & Claude Code
**GitHub:** [gabrielerapino](https://github.com/gabrielerapino)

---

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**
Cell nuclei measurements from FNA biopsies of breast masses (569 samples, 30 features).
Source: UCI ML Repository.
**Citation:** Wolberg, W., Mangasarian, O., Street, N. & Street, W. (1993). UCI ML Repository. doi:10.24432/C5DW2B

- **Target:** `diagnosis` — M = Malignant (1), B = Benign (0)
- **Class distribution:** 357 Benign (62.7%), 212 Malignant (37.3%)
- **Features:** 30 numerical features (mean, SE, worst for 10 nuclear measurements)

---

## Project Structure

```
breast-cancer-ml-analysis-2/
├── input/
│   └── wdbc.csv                  # Raw dataset
├── notebooks/
│   └── analysis.ipynb            # Fully executed notebook (9 sections)
├── src/
│   ├── preprocessing.py          # Data loading, encoding, splitting, scaling
│   ├── evaluation.py             # Metrics, confusion matrices, ROC/PR plots
│   └── run_analysis.py           # Standalone script version of the pipeline
├── outputs/
│   ├── models/
│   │   └── best_model.pkl        # Best model (Logistic Regression)
│   └── plots/                    # All generated figures (PNG)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Methodology

### Data Preparation
- **Train/Test split:** 80/20 stratified by class label (455 train, 114 test), `random_state=42`
- **Feature scaling:** `StandardScaler` fitted **only on the training set** to prevent data leakage. The fitted scaler is then applied to both train and test sets.
- **Encoding:** Diagnosis label-encoded — M → 1, B → 0

### Models Trained
| Model | Notes |
|---|---|
| Logistic Regression | L2 regularisation, `max_iter=1000` |
| Decision Tree | Default depth (baseline) |
| Random Forest | 100 trees baseline; GridSearchCV tuned |
| Gradient Boosting | 100 estimators baseline; GridSearchCV tuned |

### Hyperparameter Tuning
GridSearchCV with 5-fold cross-validation, scored on **ROC-AUC**, for Random Forest and Gradient Boosting.

---

## Results

### Complete Metrics Table — All Models (Test Set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | **0.9960** |
| Decision Tree | 0.9298 | 0.9048 | 0.9048 | 0.9048 | 0.9246 |
| Random Forest | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9929 |
| Gradient Boosting | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9947 |
| Random Forest (Tuned) | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9950 |
| Gradient Boosting (Tuned) | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9954 |

**Best model: Logistic Regression** (ROC-AUC = 0.9960)

### Why Logistic Regression Wins

Despite being the simplest model, Logistic Regression achieves the highest ROC-AUC due to:

1. **Near-linear separability** — EDA shows malignant and benign samples are largely linearly separable in key feature subspaces (e.g., `concave_points_mean` vs `radius_mean`). Logistic Regression is optimally designed for this structure.
2. **L2 regularisation handles multicollinearity** — Many features are highly correlated (radius/perimeter/area groups). L2 regularisation distributes weights across correlated features, producing stable, well-calibrated probability estimates that directly improve AUC.
3. **Small sample size** — With 455 training samples, complex ensembles have insufficient data to exploit their non-linear capacity without overfitting. Logistic Regression's bias-variance trade-off is well-suited to this scale.
4. **Better-calibrated probabilities** — Tree-based models often produce poorly calibrated scores (clustered near 0/1). Logistic Regression produces a smoother probability distribution, leading to a more accurate ROC curve.

---

## Threshold Analysis

For clinical use, the classification threshold is adjusted based on context:

| Context | Threshold | Rationale |
|---|---|---|
| **Population screening** | **0.3** | Minimise missed malignancies (false negatives); accept more false positives |
| **General use** | 0.5 | Balanced accuracy |
| **Confirmatory / pre-surgical** | 0.6–0.7 | Minimise unnecessary invasive follow-up (false positives) |

At threshold = 0.3 (screening): Recall improves substantially, ensuring near-complete detection of malignant cases.

---

## Key SHAP Findings

Top predictors of malignancy (mean |SHAP| value, Logistic Regression):
- **`concave_points_worst`** — nuclear concavity; highest in malignant cells
- **`radius_worst`** / **`perimeter_worst`** / **`area_worst`** — nuclear size; malignant nuclei are larger
- **`concavity_worst`** — measure of nuclear irregularity
- **`texture_worst`** — coarser nuclear texture in cancer

These findings are fully consistent with established cytological criteria for malignancy.

---

## Setup & Reproduction

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run standalone analysis script
python src/run_analysis.py

# OR execute the notebook
jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --output analysis.ipynb
```

---

## Outputs

All plots are saved to `outputs/plots/`:

| File | Description |
|---|---|
| `class_distribution.png` | Bar chart of class counts |
| `feature_distributions.png` | Histograms by class for top mean features |
| `correlation_heatmap.png` | Lower-triangle correlation matrix |
| `pairplot_top_features.png` | Pairplot of 4 most discriminative features |
| `confusion_matrices_all.png` | All 6 model confusion matrices |
| `roc_curves.png` | ROC curves for all models |
| `precision_recall_curve.png` | PR curve for best model |
| `threshold_analysis.png` | Precision & Recall vs threshold |
| `confusion_matrix_clinical_threshold.png` | Comparison: default vs screening threshold |
| `shap_summary.png` | SHAP beeswarm plot |
| `shap_bar.png` | SHAP global feature importance bar chart |

Best model saved to `outputs/models/best_model.pkl`.

---

## Limitations & Next Steps

**Limitations:**
- Dataset limited to 569 samples from a single institution
- Single diagnostic modality (FNA measurements only)
- No prospective validation
- Real-world screening populations have much lower malignancy prevalence (~0.5-1%), which would reduce precision significantly

**Next Steps:**
1. Probability calibration (Platt scaling / isotonic regression) for ensemble models
2. Cross-dataset validation on independent FNA cohorts
3. Cost-sensitive learning with explicit false-negative penalty
4. Feature engineering (ratios, polynomial interactions)
5. Fairness analysis across demographic subgroups
