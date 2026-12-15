# Neural Network Architectures & Optimization Algorithms in Classification Tasks

**Authors:** Guilherme Basílio (2100123) & Carlos Santos (2128623) <br>
**Institution:** University of Madeira <br>
**Course:** Artificial Neural Networks (2026/2027) <br>
**Date:** December 2026

---

An end-to-end comparative machine learning framework implemented **from scratch in Python / NumPy** (migrated and extended from our earlier MATLAB / GNU Octave regression framework in [ann-regression-architectures-optimizers](https://github.com/basiliogod/ann-regression-architectures-optimizers)) to investigate the interplay between feedforward neural network topology (width vs. depth), first- and second-order optimization algorithms, and class-imbalance handling across binary and multiclass classification paradigms.

The pipeline spans exploratory data analysis, domain-specific feature engineering, strict anti-leakage stratified partitioning, numerically stable logit-based cross-entropy formulations verified via centered finite differences, validation-driven hyperparameter grid search, class-imbalance mitigation studies, and **540 paired experimental training runs** ($2\text{ datasets} \times 3\text{ architectures} \times 3\text{ optimizers} \times 30\text{ seeds}$).

## Project Scope & Experimental Framework

### 1. Problem Formulation & Datasets
To evaluate model capacity, optimizer dynamics, and imbalance sensitivity under contrasting data regimes, two UCI benchmark classification tasks were studied:
- **Bank Marketing (Imbalanced Binary Classification):** Predicting term deposit subscription (`yes` vs. `no`) from direct telemarketing campaign records ($N = 4\,521$ observations, $11.52\%$ positive class, $d = 48$ features after encoding). Characterized by strong class imbalance, mixed numerical/categorical variables, hidden sentinel values, and high overlapping noise.
- **Cardiotocography — CTG (Imbalanced Multiclass Classification):** Classifying fetal state (`Normal`, `Suspect`, `Pathologic`, $K = 3$) from $d = 21$ continuous physiological features extracted from fetal heart rate (FHR) and uterine contraction (UC) signals ($N = 2\,126$ observations; $77.85\%$ *Normal*, $13.88\%$ *Suspect*, $8.28\%$ *Pathologic*).

### 2. Preprocessing, Feature Engineering & Anti-Leakage Partitioning
- **Bank Marketing Engineering ($d = 48$):**
  - Excluded the *post-hoc* call duration feature (`duration`) from the main pipeline to prevent temporal data leakage (with a separate $d = 49$ ablation confirming an artificial jump in macro-F1 from $0.5868$ to $0.6958$ when included).
  - Decoupled the sentinel value `pdays == -1` ($81.95\%$ never previously contacted) into a binary indicator `prev_contacted` and replaced `-1` with `0`.
  - Applied skew-reducing logarithmic transforms: $\operatorname{sgn}(x)\ln(1+|x|)$ on `balance` and $\ln(1+x)$ on `campaign` and `previous`.
  - Preserved informative `"unknown"` categories under One-Hot Encoding and standardized continuous features via Z-score.
- **Cardiotocography Engineering ($d = 21$):** Removed footer summary rows, identifiers (`FileName`), and auxiliary target-leaking columns (`CLASS`), preserving all clinical outliers and applying training-only Z-score standardization.
- **Stratified Data Partitioning ($70\% / 15\% / 15\%$):**
  - *Bank Marketing:* $3\,165$ train / $678$ validation / $678$ test (`seed=42`).
  - *Cardiotocography:* $1\,487$ train / $318$ validation / $321$ test (`seed=42`), accompanied by a recording-level (`FileName`) overlap analysis showing that $94.1\%$ of test recordings share segments with the training set.
- **Strict Anti-Leakage:** All scaling parameters, One-Hot category vocabularies, inverse-frequency class weights $w_c = n / (K \cdot n_c)$, and decision thresholds $\tau^*$ were fitted exclusively on training/validation splits before a single final evaluation on the test set.

### 3. Neural Network Topologies & Numerical Verification
All models implement fully connected feedforward networks with $\tanh$ hidden activations, uniform **Glorot/Xavier** initialization, and numerically stable logit formulations (branch-stabilized Sigmoid + BCE for binary; max-shifted Softmax + log-sum-exp CCE for multiclass):
- **Architecture A (*Reference*):** $1$ hidden layer with $10$ neurons ($501$ params on Bank; $253$ on CTG).
- **Architecture B (*Wide*):** $1$ hidden layer with $100$ neurons ($5\,001$ params on Bank; $2\,503$ on CTG).
- **Architecture C (*Deep*):** $10$ hidden layers with $10$ neurons each ($1\,491$ params on Bank; $1\,243$ on CTG).
- **Analytical Gradient Verification:** Validated exact backpropagation gradients against centered finite differences ($\epsilon = 10^{-6}$), achieving maximum relative errors of $1.463 \times 10^{-6}$ (A), $8.443 \times 10^{-5}$ (B), and $6.267 \times 10^{-6}$ (C) on Bank, and $2.936 \times 10^{-7}$ (A), $4.968 \times 10^{-6}$ (B), and $1.625 \times 10^{-6}$ (C) on CTG.
- **Metric Implementation Verification:** Custom NumPy classification metrics (confusion matrix, precision, recall, macro/micro-F1, balanced accuracy, and Mann-Whitney $U$ ROC-AUC) matched `scikit-learn` to machine precision ($\le 1.110 \times 10^{-16}$).

### 4. Training Algorithms, Paired Protocol & Imbalance Study
- **Optimizers Implemented from Scratch:**
  1. **Mini-batch Gradient Descent ($B = 32$):** Reshuffled every epoch with validation-tuned learning rate $\eta$.
  2. **BFGS (Quasi-Newton):** Full-batch inverse Hessian approximation $\mathbf{H}_k$ with Strong Wolfe line search ($c_1 = 10^{-4}$, $c_2 = 0.9$, max $15$ line-search evaluations).
  3. **Adam ($B = 32$):** Adaptive first and second moment estimates with bias correction ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$) and tuned $\eta$.
- **Hyperparameter Tuning:** Grid search over $7$ log-spaced learning rates $[10^{-4}, 10^{0}]$ ($5$ repetitions $\times 80$ epochs, disjoint seeds `101..105`) minimizing median validation cross-entropy.
- **Paired Final Evaluation:** Executed $30$ paired runs (seeds `1..30`, identical initial weights $\boldsymbol{\theta}_0^{(k)}$ across optimizers) under an equal computational budget of **$120$ epoch-equivalents**, selecting the checkpoint with minimum validation cross-entropy.
- **Class Imbalance Study:** Evaluated inverse-frequency weighted loss $w_c = n / (K \cdot n_c)$ and validation-tuned probability thresholds $\tau^*$ across all architectures using Adam ($30$ paired runs).

---

## Key Experimental Results (Test Set)

### Bank Marketing ($d = 48$, without `duration`)
- **Baselines:** Majority Class — Acc: `0.8850`, Macro-F1: `0.4695`, ROC-AUC: `0.5000` | Logistic Regression — Acc: `0.8938`, Macro-F1: `0.6113`, ROC-AUC: `0.7048`, AP: `0.3290`.

| Architecture | Optimizer | Accuracy (Mean $\pm$ Std) | Macro-F1 ($\tau=0.5$) | ROC-AUC | Avg. Precision | Avg. Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Reference)** | Mini-batch GD | $0.8905 \pm 0.0046$ | $0.5752 \pm 0.0202$ | $0.7273 \pm 0.0087$ | $0.3536 \pm 0.0190$ | $1.67\text{ s}$ |
| **A (Reference)** | BFGS | $0.8911 \pm 0.0040$ | $0.5938 \pm 0.0187$ | $0.7236 \pm 0.0075$ | $0.3464 \pm 0.0141$ | **$0.71\text{ s}$** |
| **A (Reference)** | Adam | $0.8909 \pm 0.0036$ | $0.5868 \pm 0.0147$ | $0.7218 \pm 0.0099$ | $0.3480 \pm 0.0107$ | $1.93\text{ s}$ |
| **B (Wide)** | **Mini-batch GD** | $0.8914 \pm 0.0025$ | $0.5754 \pm 0.0188$ | **$0.7338 \pm 0.0090$** | **$0.3613 \pm 0.0105$** | $3.79\text{ s}$ |
| **B (Wide)** | **BFGS** | **$0.8939 \pm 0.0016$** | **$0.6130 \pm 0.0130$** | $0.7192 \pm 0.0064$ | $0.3514 \pm 0.0078$ | $67.04\text{ s}$ |
| **B (Wide)** | Adam | $0.8928 \pm 0.0025$ | $0.5885 \pm 0.0159$ | $0.7262 \pm 0.0093$ | $0.3576 \pm 0.0082$ | $4.98\text{ s}$ |
| **C (Deep)** | Mini-batch GD | $0.8912 \pm 0.0031$ | $0.5803 \pm 0.0267$ | $0.7187 \pm 0.0156$ | $0.3467 \pm 0.0191$ | $6.49\text{ s}$ |
| **C (Deep)** | BFGS | $0.8896 \pm 0.0041$ | $0.6077 \pm 0.0299$ | $0.7056 \pm 0.0290$ | $0.3305 \pm 0.0391$ | $6.30\text{ s}$ |
| **C (Deep)** | Adam | $0.8901 \pm 0.0035$ | $0.5732 \pm 0.0256$ | $0.7112 \pm 0.0121$ | $0.3408 \pm 0.0185$ | $7.07\text{ s}$ |

> **Imbalance Highlight (Bank):** Training unweighted models and tuning the decision threshold on validation ($\bar{\tau}^* = 0.236$) achieves the highest **Macro-F1 of `0.6602`** (Arch. B + Adam) while maintaining `87.68%` accuracy.

### Cardiotocography ($d = 21$, $K = 3$)
- **Baselines:** Majority Class — Acc: `0.7757`, Macro-F1: `0.2912` | Multinomial Logistic Regression — Acc: `0.8972`, Bal. Acc: `0.7916`, Macro-F1: `0.7916`, ROC-AUC (OvR): `0.9738`.

| Architecture | Optimizer | Accuracy (Mean $\pm$ Std) | Macro-F1 (Mean $\pm$ Std) | Bal. Accuracy | ROC-AUC (OvR) | Avg. Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Reference)** | Mini-batch GD | $0.9174 \pm 0.0124$ | $0.8345 \pm 0.0266$ | $0.8266 \pm 0.0296$ | $0.9809 \pm 0.0032$ | $1.19\text{ s}$ |
| **A (Reference)** | BFGS | $0.9057 \pm 0.0124$ | $0.8124 \pm 0.0223$ | $0.8064 \pm 0.0221$ | $0.9769 \pm 0.0043$ | **$0.43\text{ s}$** |
| **A (Reference)** | Adam | $0.9162 \pm 0.0096$ | $0.8310 \pm 0.0208$ | $0.8232 \pm 0.0220$ | $0.9816 \pm 0.0026$ | $1.34\text{ s}$ |
| **B (Wide)** | **Mini-batch GD** | **$0.9202 \pm 0.0063$** | **$0.8448 \pm 0.0158$** | $0.8344 \pm 0.0156$ | **$0.9841 \pm 0.0014$** | $2.50\text{ s}$ |
| **B (Wide)** | BFGS | $0.9076 \pm 0.0083$ | $0.8111 \pm 0.0174$ | $0.8047 \pm 0.0181$ | $0.9791 \pm 0.0027$ | $16.64\text{ s}$ |
| **B (Wide)** | Adam | $0.9030 \pm 0.0060$ | $0.8073 \pm 0.0127$ | $0.8033 \pm 0.0135$ | $0.9781 \pm 0.0018$ | $2.33\text{ s}$ |
| **C (Deep)** | Mini-batch GD | $0.9178 \pm 0.0114$ | $0.8374 \pm 0.0241$ | **$0.8385 \pm 0.0279$** | $0.9790 \pm 0.0041$ | $3.03\text{ s}$ |
| **C (Deep)** | BFGS | $0.8947 \pm 0.0269$ | $0.7806 \pm 0.0978$ | $0.7768 \pm 0.0904$ | $0.9639 \pm 0.0226$ | $3.23\text{ s}$ |
| **C (Deep)** | Adam | $0.9151 \pm 0.0128$ | $0.8327 \pm 0.0290$ | $0.8247 \pm 0.0376$ | $0.9786 \pm 0.0040$ | $3.14\text{ s}$ |

> **Imbalance Highlight (CTG):** Applying inverse-frequency class weights $w_c$ raises **Balanced Accuracy to `0.8971`** (Arch. B + Adam) and **Macro-F1 to `0.8503`** (Arch. C + Adam) without degrading overall accuracy (`91.59%`).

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
│   ├── Presentation_RNA_Assignment3.pdf           # 15-slide executive presentation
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
│   │   ├── progress_time_bank_archA.png           # Validation loss vs. wall-clock time (Bank Arq. A)
│   │   ├── progress_time_bank_archB.png           # Validation loss vs. wall-clock time (Bank Arq. B)
│   │   ├── progress_time_bank_archC.png           # Validation loss vs. wall-clock time (Bank Arq. C)
│   │   ├── progress_time_ctg_archA.png            # Validation loss vs. wall-clock time (CTG Arq. A)
│   │   ├── progress_time_ctg_archB.png            # Validation loss vs. wall-clock time (CTG Arq. B)
│   │   ├── progress_time_ctg_archC.png            # Validation loss vs. wall-clock time (CTG Arq. C)
│   │   ├── roc_pr_bank.png                        # ROC and Precision-Recall curves (Bank)
│   │   └── tuning_results.csv                     # Full validation grid-search records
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
- **Python 3.12.3** (tested inside a dedicated `.venv` virtual environment).
- Install dependencies listed in `requirements.txt`:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate        # On Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```

### Running the Full Pipeline
1. Clone the repository and navigate to the `src/` directory:
   ```bash
   git clone https://github.com/basiliogod/ann-classification-architectures-optimizers.git
   cd ann-classification-architectures-optimizers/src
   ```
2. Ensure the raw datasets are located at `../data/raw/bank.csv` and `../data/raw/CTG.xls`.
3. Launch Jupyter and run all cells from top to bottom on a clean kernel (**Kernel $\rightarrow$ Restart & Run All**):
   ```bash
   jupyter notebook main_assignment3.ipynb
   ```
4. All diagnostic tables, gradient verification checks, baseline comparisons, inline figures, and total execution runtime will render directly in the notebook, while processed splits and structured results (`.csv`, `.json`, and `300 dpi` `.png` plots) will be saved automatically under `data/processed/` and `outputs/`.