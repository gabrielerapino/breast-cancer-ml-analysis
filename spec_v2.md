# Cancer Research ML Pipeline — Project Spec

> **How to use:**
> 1. Copy this file into a new project folder as `spec.md`
> 2. Fill in the CONFIG section (only 10 fields)
> 3. Place your dataset in the `input/` subfolder
> 4. Open Claude Code in the project folder and run: `Read spec.md and execute the project`

---

## CONFIG

### Dataset

| Variable | Value |
|----------|-------|
| `DATASET_NAME` | _e.g. Breast Cancer Wisconsin Diagnostic_ |
| `INPUT_FILENAME` | _e.g. wdbc.csv_ |
| `TARGET_COLUMN` | _e.g. diagnosis_ |
| `TARGET_TYPE` | _binary / multiclass / regression_ |
| `ID_COLUMNS_TO_DROP` | _e.g. id (leave blank if none)_ |
| `DATASET_DESCRIPTION` | _One sentence: what this data is and where it comes from_ |
| `DATASET_CITATION` | _e.g. Wolberg et al. (1993), UCI ML Repository_ |

### Project

| Variable | Value |
|----------|-------|
| `PROJECT_SLUG` | _e.g. breast-cancer-ml-analysis_ |
| `AUTHOR_NAME` | _your name_ |
| `AUTHOR_GITHUB` | _your GitHub username_ |

---

## FOLDER STRUCTURE

Before:
```
{PROJECT_SLUG}/
├── spec.md                ← this file, filled in
└── input/
    └── {INPUT_FILENAME}   ← dataset, downloaded by you
```

After Claude Code runs:
```
{PROJECT_SLUG}/
├── spec.md
├── README.md
├── requirements.txt
├── .gitignore
├── input/
│   └── {INPUT_FILENAME}
├── notebooks/
│   └── analysis.ipynb
├── src/
│   └── (modules as needed)
└── outputs/
    ├── plots/
    └── models/
```

---

## INSTRUCTIONS FOR CLAUDE CODE

You are a senior data scientist. Your task is to build a complete, reproducible
ML analysis of a cancer research dataset and publish it as a GitHub-ready project.

### What you receive
- A dataset in `input/{INPUT_FILENAME}`
- A target column: `{TARGET_COLUMN}` (problem type: `{TARGET_TYPE}`)
- Columns to drop: `{ID_COLUMNS_TO_DROP}`
- Context: `{DATASET_DESCRIPTION}`

### What you decide autonomously
You make ALL analytical decisions and explain your reasoning in the notebook.
This includes but is not limited to:

- **Data understanding**: infer file format, separator, encoding, dtypes automatically
- **Exploratory analysis**: choose the most informative visualizations for this specific dataset
- **Preprocessing**: decide how to handle missing values, outliers, encoding, scaling based on what you find in the data
- **Feature engineering**: create new features if it makes sense, select the most relevant ones
- **Model selection**: choose which models to try based on the dataset characteristics (size, feature types, class balance). Try at least 4 different approaches. Include at least one interpretable model and one ensemble/boosting method
- **Hyperparameter tuning**: use cross-validation to optimize the most promising models
- **Evaluation**: pick the right metrics for this problem (consider class imbalance if present). Explain which metric matters most in a clinical context and why
- **Interpretability**: use SHAP, feature importance, or other methods to explain what the models learned. This is critical — in cancer research, knowing WHY a model predicts matters as much as accuracy
- **Conclusions**: summarize findings as a researcher would, including limitations and next steps

### Notebook structure
Create `notebooks/analysis.ipynb` with these sections:

1. **Introduction** — what is this dataset, why it matters, citation
2. **Data Loading & First Look** — shape, types, sample rows, basic stats
3. **Exploratory Data Analysis** — your choice of visualizations, with commentary
4. **Data Preparation** — preprocessing decisions, explained (see Data Leakage Rule below)
5. **Modeling** — model selection rationale, training, hyperparameter tuning
6. **Evaluation** — metrics comparison, confusion matrices, ROC curves, best model (see Evaluation Rules below)
7. **Threshold Analysis** — how metrics change across classification thresholds (see Threshold Analysis section below)
8. **Interpretability** — feature importance, SHAP, what drives predictions
9. **Conclusions** — findings, clinical relevance, limitations, next steps

Each section must include markdown cells explaining your reasoning — not just code.
Write as a data scientist presenting to a research audience.

### MANDATORY REQUIREMENTS (learned from previous projects)

These are non-negotiable quality standards that must be present in every project.

#### 1. Threshold Analysis (new section 7)
For classification problems, add a dedicated section between Evaluation and
Interpretability that includes:
- A **precision-recall curve** showing the tradeoff at different thresholds
- A **recall vs threshold** and **precision vs threshold** plot
- A markdown cell discussing what threshold you would choose in a **screening
  context** (maximize recall, accept more false positives) vs a **confirmatory
  diagnostic context** (balance precision and recall)
- Show the confusion matrix at the suggested clinical threshold (not just 0.5)

#### 2. Explain Why the Winning Model Wins
After selecting the best model, add a dedicated markdown cell that explains
WHY this model outperformed the others, relating it to the specific
characteristics of this dataset. For example:
- "Logistic Regression wins because the dataset is small (569 samples), features
  are well-separated, and L2 regularization handles the multicollinearity among
  size-related features effectively."
- Do NOT just state which model is best — explain the reason.

#### 3. Data Leakage Prevention — Explain It
When fitting the scaler (StandardScaler, MinMaxScaler, etc.) on training data
only, add a markdown explanation of WHY this matters:
- "The scaler is fitted exclusively on training data. If we fitted it on the
  entire dataset, statistics from the test set would leak into the transformation,
  producing an overly optimistic evaluation that would not reflect real-world
  performance."
- This applies to any preprocessing step that computes statistics from data
  (imputation, encoding, etc.).

#### 4. Complete Metrics Table in README
The README.md results table MUST include ALL metrics (Accuracy, Precision,
Recall, F1, ROC-AUC) for ALL models compared — no missing values, no dashes.
Every cell must contain a number.

#### 5. Complete Metrics for All Models in Notebook
The evaluation section in the notebook must present a single comparison table
with ALL metrics for EVERY model (both baseline and tuned). Do not show partial
metrics for some models and full metrics only for the winner.

### Project deliverables
- `notebooks/analysis.ipynb` — fully executed, no errors
- `src/` — clean Python modules (your choice of organization)
- `outputs/plots/` — all plots saved as PNG
- `outputs/models/` — best model saved as pickle
- `README.md` — project overview, **complete** key results table, how to reproduce
- `requirements.txt` — all dependencies with pinned versions
- `.gitignore` — Python/Jupyter/venv

### Quality standards
- Set random seed (42) everywhere for reproducibility
- Clean visualizations with consistent style, clear titles and labels
- Code should be modular and well-commented
- The notebook should tell a coherent analytical story from start to finish

---

## EXAMPLE — Breast Cancer Wisconsin

```
CONFIG filled in:

DATASET_NAME         = Breast Cancer Wisconsin Diagnostic
INPUT_FILENAME       = wdbc.csv
TARGET_COLUMN        = diagnosis
TARGET_TYPE          = binary
ID_COLUMNS_TO_DROP   = id
DATASET_DESCRIPTION  = Cell nuclei measurements from FNA biopsies of breast masses (569 samples, 30 features). Source: UCI ML Repository.
DATASET_CITATION     = Wolberg, W., Mangasarian, O., Street, N. & Street, W. (1993). UCI ML Repository. doi:10.24432/C5DW2B

PROJECT_SLUG         = breast-cancer-ml-analysis
AUTHOR_NAME          = Gabriele Rapino
AUTHOR_GITHUB        = gabrielerapino
```
