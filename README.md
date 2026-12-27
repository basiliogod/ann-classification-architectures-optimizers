# Neural Network Architectures & Optimization Algorithms in Classification Tasks

**Authors:** Guilherme Basílio (2100123) & Carlos Santos (2128623) <br>
**Institution:** University of Madeira <br>
**Course:** Artificial Neural Networks (2026/2027) <br>
**Date:** December 2026

---

An end-to-end comparative machine learning framework implemented **from scratch in Python / NumPy** (migrated and extended from our earlier MATLAB / GNU Octave regression framework in [ann-regression-architectures-optimizers](https://github.com/basiliogod/ann-regression-architectures-optimizers)) to investigate the interplay between feedforward neural network topology (width vs. depth), first- and second-order optimization algorithms, and class-imbalance handling across binary and multiclass classification paradigms.

The pipeline spans exploratory data analysis, domain-specific feature engineering, fixed stratified partitioning with training-only preprocessing, numerically stable logit-based cross-entropy formulations verified via centered finite differences, validation-driven hyperparameter grid search, class-imbalance mitigation studies, and **540 paired experimental training runs** ($2\text{ datasets} \times 3\text{ architectures} \times 3\text{ optimizers} \times 30\text{ seeds}$).

## Project Scope & Experimental Framework

### 1. Problem Formulation & Datasets
To evaluate model capacity, optimizer dynamics, and imbalance sensitivity under contrasting data regimes, two UCI benchmark classification tasks were studied:
- **Bank Marketing (Imbalanced Binary Classification):** Predicting term deposit subscription (`yes` vs. `no`) from direct telemarketing campaign records ($N = 4\,521$ observations, $11.52\%$ positive class, $d = 48$ features after encoding). Characterized by strong class imbalance, mixed numerical/categorical variables, hidden sentinel values, and high overlapping noise.
- **Cardiotocography — CTG (Imbalanced Multiclass Classification):** Classifying fetal state (`Normal`, `Suspect`, `Pathologic`, $K = 3$) from $d = 21$ continuous physiological features extracted from fetal heart rate (FHR) and uterine contraction (UC) signals ($N = 2\,126$ observations; $77.85\%$ *Normal*, $13.88\%$ *Suspect*, $8.28\%$ *Pathologic*).

### 2. Preprocessing, Feature Engineering & Stratified Partitioning
- **Bank Marketing Engineering ($d = 48$):**
  - Excluded the *post-hoc* call duration feature (`duration`) from the main pipeline because it is unavailable before the call. A separate $d = 49$ experiment with Architecture A + Adam raises macro-F1 from $0.5868$ to $0.6958$ and ROC-AUC from $0.7218$ to $0.8965$.
  - Decoupled the sentinel value `pdays == -1` ($81.95\%$ never previously contacted) into a binary indicator `prev_contacted` and replaced `-1` with `0`.
  - Applied skew-reducing logarithmic transforms: $\text{sgn}(x)\ln(1+|x|)$ on `balance` and $\ln(1+x)$ on `campaign` and `previous`.
  - Preserved informative `"unknown"` categories under One-Hot Encoding and standardized continuous features via Z-score.
- **Cardiotocography Engineering ($d = 21$):** Removed footer rows, identifiers from the inputs, and auxiliary columns (`CLASS`). Selected the six per-second event rates (`AC.1`–`DP.1`) alongside the remaining 15 features, preserved clinical outliers, and applied training-only Z-score standardization.
- **Stratified Data Partitioning ($70\% / 15\% / 15\%$):**
  - *Bank Marketing:* $3\,165$ train / $678$ validation / $678$ test (`seed=42`).
  - *Cardiotocography:* $1\,487$ train / $318$ validation / $321$ test (`seed=42`), accompanied by a recording-level (`FileName`) overlap analysis showing that $94.1\%$ of test recordings share segments with the training set.
- **Preprocessing and Model Selection:** Scaling parameters, One-Hot category vocabularies and inverse-frequency class weights $w_c = n / (K \cdot n_c)$ are fitted on training data. Checkpoints, learning rates and decision thresholds $\tau^*$ are selected on validation data. The test-set recording overlap in CTG may make generalization estimates optimistic.

### 3. Neural Network Topologies & Numerical Verification
All models implement fully connected feedforward networks with $\tanh$ hidden activations, uniform **Glorot/Xavier** initialization, and numerically stable logit formulations (branch-stabilized Sigmoid + BCE for binary; max-shifted Softmax + log-sum-exp CCE for multiclass):
- **Architecture A (*Reference*):** $1$ hidden layer with $10$ neurons ($501$ params on Bank; $253$ on CTG).
- **Architecture B (*Wide*):** $1$ hidden layer with $100$ neurons ($5\,001$ params on Bank; $2\,503$ on CTG).
- **Architecture C (*Deep*):** $10$ hidden layers with $10$ neurons each ($1\,491$ params on Bank; $1\,243$ on CTG).
- **Analytical Gradient Verification:** Validated exact backpropagation gradients against centered finite differences ($\epsilon = 10^{-6}$), achieving maximum relative errors of $1.463 \times 10^{-6}$ (A), $8.443 \times 10^{-5}$ (B), and $6.267 \times 10^{-6}$ (C) on Bank, and $1.849 \times 10^{-7}$ (A), $1.294 \times 10^{-5}$ (B), and $7.144 \times 10^{-7}$ (C) on CTG.
- **Metric Implementation Verification:** Custom NumPy classification metrics (confusion matrix, precision, recall, macro/micro-F1, balanced accuracy, and Mann-Whitney $U$ ROC-AUC) matched `scikit-learn` to machine precision (maximum absolute difference of $5.551 \times 10^{-17}$ for both datasets).

### 4. Training Algorithms, Paired Protocol & Imbalance Study
- **Optimizers Implemented from Scratch:**
  1. **Mini-batch Gradient Descent ($B = 32$):** Reshuffled every epoch with validation-tuned learning rate $\eta$.
  2. **BFGS (Quasi-Newton):** Full-batch inverse Hessian approximation $\mathbf{H}_k$ with Strong Wolfe line search ($c_1 = 10^{-4}$, $c_2 = 0.9$, max $15$ line-search evaluations). On exhaustion, the line search returns the best finite candidate found, or the starting point if all candidates are non-finite. A decrease in loss is not guaranteed.
  3. **Adam ($B = 32$):** Adaptive first and second moment estimates with bias correction ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$) and tuned $\eta$.
- **Hyperparameter Tuning:** Grid search over $7$ log-spaced learning rates $[10^{-4}, 10^{0}]$ ($5$ repetitions $\times 80$ epochs, disjoint seeds `101..105`), selecting the learning rate with the lowest median of the minimum validation cross-entropy observed at 5-epoch evaluation intervals. The separate stratified 5-fold cross-validation selects the learning rate of a custom linear classifier. The neural networks use the fixed validation split.
- **Paired Final Evaluation:** Executed $30$ paired runs (seeds `1..30`, identical initial weights $\boldsymbol{\theta}_0^{(k)}$ across optimizers) under a shared budget of **$120$ epoch-equivalents**, selecting the checkpoint with minimum validation cross-entropy. All 540 final runs completed the budget with no divergence flags. The notebook preserves per-run final metrics and summaries, plus aggregate tuning results for 420 fits.
- **Class Imbalance Study:** Evaluated inverse-frequency weighted loss $w_c = n / (K \cdot n_c)$ across all architectures using Adam ($30$ paired runs), with additional validation-tuned thresholds $\tau^*$ on Bank.

---

## Key Experimental Results (Test Set)

### Bank Marketing ($d = 48$, without `duration`)
- **Baselines:** Majority Class — Acc: `0.8850`, Macro-F1: `0.4695`, ROC-AUC: `0.5000` | Logistic Regression — Acc: `0.8938`, Macro-F1: `0.6113`, ROC-AUC: `0.7048`, AP: `0.3290`.

| Architecture | Optimizer | Accuracy (Mean $\pm$ Std) | Macro-F1 ($\tau=0.5$) | ROC-AUC | Avg. Precision | Avg. Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Reference)** | Mini-batch GD | $0.8905 \pm 0.0046$ | $0.5752 \pm 0.0202$ | $0.7273 \pm 0.0087$ | $0.3536 \pm 0.0190$ | $3.02\text{ s}$ |
| **A (Reference)** | BFGS | $0.8911 \pm 0.0040$ | $0.5938 \pm 0.0187$ | $0.7236 \pm 0.0075$ | $0.3464 \pm 0.0141$ | **$1.79\text{ s}$** |
| **A (Reference)** | Adam | $0.8909 \pm 0.0036$ | $0.5868 \pm 0.0147$ | $0.7218 \pm 0.0099$ | $0.3480 \pm 0.0107$ | $3.83\text{ s}$ |
| **B (Wide)** | **Mini-batch GD** | $0.8914 \pm 0.0025$ | $0.5754 \pm 0.0188$ | **$0.7338 \pm 0.0090$** | **$0.3613 \pm 0.0105$** | $6.73\text{ s}$ |
| **B (Wide)** | **BFGS** | **$0.8939 \pm 0.0016$** | **$0.6130 \pm 0.0130$** | $0.7192 \pm 0.0064$ | $0.3514 \pm 0.0078$ | $196.98\text{ s}$ |
| **B (Wide)** | Adam | $0.8928 \pm 0.0025$ | $0.5885 \pm 0.0159$ | $0.7262 \pm 0.0093$ | $0.3576 \pm 0.0082$ | $9.23\text{ s}$ |
| **C (Deep)** | Mini-batch GD | $0.8912 \pm 0.0031$ | $0.5803 \pm 0.0267$ | $0.7187 \pm 0.0156$ | $0.3467 \pm 0.0191$ | $14.03\text{ s}$ |
| **C (Deep)** | BFGS | $0.8898 \pm 0.0040$ | $0.6122 \pm 0.0153$ | $0.7106 \pm 0.0132$ | $0.3365 \pm 0.0204$ | $10.77\text{ s}$ |
| **C (Deep)** | Adam | $0.8901 \pm 0.0035$ | $0.5732 \pm 0.0256$ | $0.7112 \pm 0.0121$ | $0.3408 \pm 0.0185$ | $14.82\text{ s}$ |

> **Imbalance Highlight (Bank):** Among the Adam imbalance-study regimes, training unweighted models and tuning the decision threshold on validation ($\bar{\tau}^* = 0.236$) achieves the highest **Macro-F1 of `0.6602`** (Arch. B + Adam) while maintaining `87.68%` accuracy.

### Cardiotocography ($d = 21$, $K = 3$)
- **Baselines:** Majority Class — Acc: `0.7757`, Macro-F1: `0.2912` | Multinomial Logistic Regression — Acc: `0.9097`, Bal. Acc: `0.8102`, Macro-F1: `0.8142`, ROC-AUC (OvR): `0.9723`.

| Architecture | Optimizer | Accuracy (Mean $\pm$ Std) | Macro-F1 (Mean $\pm$ Std) | Bal. Accuracy | ROC-AUC (OvR) | Avg. Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Reference)** | Mini-batch GD | $0.9177 \pm 0.0100$ | $0.8371 \pm 0.0217$ | $0.8277 \pm 0.0236$ | $0.9784 \pm 0.0029$ | $2.20\text{ s}$ |
| **A (Reference)** | BFGS | $0.9025 \pm 0.0117$ | $0.8052 \pm 0.0209$ | $0.8024 \pm 0.0232$ | $0.9745 \pm 0.0038$ | **$0.72\text{ s}$** |
| **A (Reference)** | Adam | $0.9161 \pm 0.0074$ | $0.8325 \pm 0.0146$ | $0.8274 \pm 0.0157$ | $0.9797 \pm 0.0020$ | $2.36\text{ s}$ |
| **B (Wide)** | **Mini-batch GD** | **$0.9308 \pm 0.0091$** | **$0.8645 \pm 0.0201$** | **$0.8544 \pm 0.0206$** | **$0.9839 \pm 0.0016$** | $3.39\text{ s}$ |
| **B (Wide)** | BFGS | $0.9085 \pm 0.0050$ | $0.8125 \pm 0.0124$ | $0.8062 \pm 0.0134$ | $0.9766 \pm 0.0024$ | $42.99\text{ s}$ |
| **B (Wide)** | Adam | $0.9087 \pm 0.0070$ | $0.8166 \pm 0.0151$ | $0.8114 \pm 0.0152$ | $0.9776 \pm 0.0015$ | $3.81\text{ s}$ |
| **C (Deep)** | Mini-batch GD | $0.9124 \pm 0.0132$ | $0.8260 \pm 0.0282$ | $0.8223 \pm 0.0350$ | $0.9768 \pm 0.0047$ | $6.40\text{ s}$ |
| **C (Deep)** | BFGS | $0.9007 \pm 0.0149$ | $0.7964 \pm 0.0361$ | $0.7882 \pm 0.0388$ | $0.9693 \pm 0.0071$ | $6.04\text{ s}$ |
| **C (Deep)** | Adam | $0.9138 \pm 0.0147$ | $0.8277 \pm 0.0302$ | $0.8172 \pm 0.0367$ | $0.9769 \pm 0.0033$ | $7.21\text{ s}$ |

> **Imbalance Highlight (CTG):** With class-weighted loss, Architecture B + Adam raises balanced accuracy to **`0.8991`**, macro-F1 to **`0.8492`** and accuracy to `91.68%`, with recall of `87.04%` for *Suspect* and `90.00%` for *Pathologic*. Weighting improves minority recall in all three Adam configurations, with accuracy decreasing in A and C. Unweighted B + GD still achieves the highest overall accuracy and macro-F1.

### Main Findings

- **Architecture and baselines:** Architecture B provides the strongest overall results, depending on the optimizer and metric. B + GD improves ROC-AUC over logistic regression on Bank (0.7338 vs. 0.7048) and macro-F1 on CTG (0.8645 vs. 0.8142). B + BFGS achieves the highest mean macro-F1 at the standard Bank threshold (0.6130), close to logistic regression (0.6113).
- **Convergence and cost:** BFGS reduces the initial loss rapidly in several configurations. Its dense inverse-Hessian update has quadratic cost in parameter count per step, with B + BFGS averaging 196.98 s on Bank compared with 6.73 s for GD and 9.23 s for Adam. The time-based curves estimate intermediate elapsed time by linear interpolation of each run's measured total duration.
- **Overfitting and depth:** The training and validation losses separate substantially, particularly for B + BFGS on both datasets. Checkpoint selection mitigates overfitting. Deep networks generally have greater variability across seeds, especially on CTG. Vanishing gradients are a possible explanation, as layer-wise gradient norms were outside the evaluation.
- **Evaluation limitations:** The ROC/PR curves and CTG per-class bars select representative algorithms retrospectively using test metrics. CTG recording overlap (94.1% of test recordings also represented in training) limits conclusions about performance on independent recordings.

**Final execution:** 13,312.37 seconds (221.87 minutes) for the complete study.

---

## Repository Structure

```text
├── data/
│   ├── processed/
│   │   ├── bank_processed.csv                     # Stratified 70/15/15 Bank dataset without duration (d=48)
│   │   ├── bank_with_dur_processed.csv            # Stratified 70/15/15 Bank dataset with log(1+duration) (d=49)
│   │   └── ctg_processed.csv                      # Stratified 70/15/15 CTG dataset (d=21, K=3)
│   └── raw/
│       ├── bank.csv                               # Original UCI Bank Marketing 10% sample (N=4521)
│       └── CTG.xls                                # Original UCI Cardiotocography dataset (N=2126)
│
├── docs/
│   ├── Assignment_III_2026-27.pdf                 # Official course assignment specification (Classification Task)
│   ├── Presentation_RNA_Assignment3.pdf           # Planned presentation (pending)
│   ├── Report_RNA_Assignment3.pdf                 # Final IEEE conference report
│   └── Report_RNA_Assignment3.tex                 # IEEE conference report in LaTeX
│
├── outputs/
│   ├── eda/
│   │   ├── eda_bank_cat_bars.png                  # Bank categorical frequency distributions
│   │   ├── eda_bank_corr.png                      # Bank numerical Pearson correlation matrix
│   │   ├── eda_bank_num_hist_box.png              # Bank numerical histograms & conditional boxplots
│   │   ├── eda_bank_target_unk_rates.png          # Bank target balance, "unknown" rates & subscription rates
│   │   ├── eda_ctg_boxplots_by_class.png          # CTG 21-feature boxplots grouped by fetal state (N/S/P)
│   │   ├── eda_ctg_corr.png                       # CTG 21x21 Pearson correlation matrix
│   │   ├── eda_ctg_pairplot.png                   # CTG pairwise scatter matrix for top discriminative features
│   │   └── eda_ctg_target_and_hist.png            # CTG class distribution & feature histograms
│   ├── imbalance/
│   │   ├── imbalance_bank.png                     # Unweighted vs. class-weighted & threshold-tuned comparison (Bank)
│   │   └── imbalance_ctg.png                      # Unweighted vs. class-weighted comparison (CTG)
│   ├── results/
│   │   ├── boxplot_macro_f1_bank.png              # Custom box plots of 30-run test Macro-F1 (Bank)
│   │   ├── boxplot_macro_f1_ctg.png               # Custom box plots of 30-run test Macro-F1 (CTG)
│   │   ├── cm_grid_bank.png                       # 3x3 normalized confusion matrices (Bank)
│   │   ├── cm_grid_ctg.png                        # 3x3 normalized confusion matrices (CTG)
│   │   ├── ctg_per_class_metrics.png              # Per-class Precision, Recall & F1 bar charts (CTG)
│   │   ├── final_results_all.csv                  # Consolidated 540-run experimental metrics table
│   │   ├── final_results_all.json                 # Summary metadata, optimal LRs, baselines & total runtime
│   │   ├── final_results_bank.csv                 # 270-run test metrics for Bank Marketing
│   │   ├── final_results_ctg.csv                  # 270-run test metrics for Cardiotocography
│   │   ├── progress_ep_bank_archA.png             # Median & IQR loss curves vs. epoch-equivalents (Bank Arq. A)
│   │   ├── progress_ep_bank_archB.png             # Median & IQR loss curves vs. epoch-equivalents (Bank Arq. B)
│   │   ├── progress_ep_bank_archC.png             # Median & IQR loss curves vs. epoch-equivalents (Bank Arq. C)
│   │   ├── progress_ep_ctg_archA.png              # Median & IQR loss curves vs. epoch-equivalents (CTG Arq. A)
│   │   ├── progress_ep_ctg_archB.png              # Median & IQR loss curves vs. epoch-equivalents (CTG Arq. B)
│   │   ├── progress_ep_ctg_archC.png              # Median & IQR loss curves vs. epoch-equivalents (CTG Arq. C)
│   │   ├── progress_time_bank_archA.png           # Validation loss vs. estimated elapsed time (Bank Arq. A)
│   │   ├── progress_time_bank_archB.png           # Validation loss vs. estimated elapsed time (Bank Arq. B)
│   │   ├── progress_time_bank_archC.png           # Validation loss vs. estimated elapsed time (Bank Arq. C)
│   │   ├── progress_time_ctg_archA.png            # Validation loss vs. estimated elapsed time (CTG Arq. A)
│   │   ├── progress_time_ctg_archB.png            # Validation loss vs. estimated elapsed time (CTG Arq. B)
│   │   ├── progress_time_ctg_archC.png            # Validation loss vs. estimated elapsed time (CTG Arq. C)
│   │   ├── roc_pr_bank.png                        # ROC and Precision-Recall curves (Bank)
│   │   └── tuning_results.csv                     # Aggregated validation grid-search results (84 rows)
│   └── tuning/
│       ├── tuning_bank.png                        # Learning rate validation curves (Bank)
│       └── tuning_ctg.png                         # Learning rate validation curves (CTG)
│
├── src/
│   ├── ann_lib.py                                 # Self-contained library (imports, constants & documented functions)
│   └── main_assignment3.ipynb                     # Master Jupyter Notebook orchestrating Steps 1 through 10
│
├── README.md                                      # Project documentation
└── requirements.txt                               # Python dependencies
```

---

## Execution Guide

### Prerequisites
- **Python 3.12** (tested with **Python 3.12.3** inside a dedicated `.venv` virtual environment). Newer releases (e.g., 3.14/3.15) may fail to install prebuilt wheels for some scientific packages.
  - **Windows (if Python 3.12 is not installed):** install it alongside existing versions via `winget install Python.Python.3.12` (or from [python.org](https://www.python.org/downloads/windows/) with *"Add python.exe to PATH"* checked), then verify with `py -0`.
- **Git** installed locally.

### Setup & Installation
1. **Clone the repository and enter the project root:**
   ```bash
   git clone https://github.com/basiliogod/ann-classification-architectures-optimizers.git
   cd ann-classification-architectures-optimizers
   ```

2. **Create and activate a `.venv` using Python 3.12:**

   *Linux / macOS:*
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

   *Windows (Git Bash):*
   ```bash
   py -3.12 -m venv .venv
   source .venv/Scripts/activate
   ```

   *Windows (PowerShell):*
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(Confirm `(.venv)` appears in your prompt and `python --version` reports `Python 3.12.x`.)*

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify the raw datasets:**
   Confirm that both files exist in `data/raw/`:
   - `data/raw/bank.csv`
   - `data/raw/CTG.xls`

### Running the Full Pipeline
1. Navigate to `src/` and launch Jupyter:
   ```bash
   cd src
   jupyter notebook main_assignment3.ipynb
   ```
   *(Alternatively, open `src/main_assignment3.ipynb` in VS Code and select the `.venv (Python 3.12.x)` kernel.)*

2. Run all cells from top to bottom on a clean kernel (**Kernel $\rightarrow$ Restart & Run All**).

3. **Outputs & runtime:** All diagnostic tables, gradient verification checks, baseline comparisons, inline figures, and total execution runtime will render directly in the notebook. Processed splits and structured results (`.csv`, `.json`, and `300 dpi` `.png` plots) are saved automatically under `data/processed/` and `outputs/`.
   > **Note:** Running the full 540-run experimental pipeline takes approximately **3h 40m** (`13312 s` in our reference run), primarily due to the dense inverse-Hessian updates in Architecture B + BFGS.
