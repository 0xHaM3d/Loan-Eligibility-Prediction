# Loan Eligibility Prediction

A machine learning classification project to automate loan approval decisions for bank account holders. Built with Logistic Regression, KNN, and ANN - with a focus on correctly identifying high-risk applicants (defaulters) rather than just maximizing overall accuracy.

> **TL;DR:** Final model is Logistic Regression with 10 hand-picked features and a tuned decision threshold of 0.67. Achieved ROC-AUC of 0.87 and pushed defaulter detection (Class 0 Recall) from a 0.55 baseline up to 0.72.

---

## Table of Contents

- [Background](#background)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Key Findings](#key-findings)
- [License](#license)

---

## Background

Standard loan approval workflows rely heavily on manual review, which is slow and inconsistent. This project explores whether a relatively small, real-world dataset (614 records) is enough to train a reliable classifier - and more importantly, whether common techniques like SMOTE or threshold tuning can bring defaulter detection to an acceptable level without sacrificing too much on the approval side.

The short answer: yes, but SMOTE turned out to be unnecessary. More on that below.

---

## Dataset

- **Source:** Loan prediction dataset (614 records, 12 original features)
- **Target variable:** `Loan_Status` - `1` = Approved, `0` = Rejected (defaulter)
- **Class distribution:** ~69% approved, ~31% rejected - moderately imbalanced

**Missing values handled at ingestion:**

| Column | Missing | Strategy |
|--------|---------|----------|
| Credit_History | 50 | Mode |
| Self_Employed | 32 | Mode |
| LoanAmount | 22 | Median |
| Dependents | 15 | Mode |
| Loan_Amount_Term | 14 | Mode |
| Gender | 13 | Mode |
| Married | 3 | Mode |

Median was used for `LoanAmount` because the distribution is right-skewed. Everything else is categorical, so mode made more sense.

---

## Project Structure


```
loan-eligibility-prediction/
├── main.py
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── train.py
│   ├── optimize.py
│   ├── predict.py
│   ├── visualize.py
│   └── logger.py  
│      
├── data/
│   └── loan_data.csv
│
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_baseline_models.ipynb
│   ├── 03_imbalance_handling.ipynb
│   └── 04_threshold_tuning.ipynb
│
├── models/
├── outputs/
│
├── requirements.txt
├── README.md
│   
└── LoanEligibility_Presentation.pdf      
```
---

## Methodology

### 1. Feature Engineering

Started with 12 raw features and ended up with 18 after adding:

- `EMI_to_Income_Ratio` — monthly installment burden relative to income
- `Loan_to_Income_Ratio` — leverage ratio
- `Income_per_Dependent` — net capacity after dependents
- `Total_Income` — applicant + co-applicant income
- `Risk_Score` — composite index (ended up being a weak predictor, dropped later)
- `EMI` — estimated monthly installment

Feature importance was evaluated using ANOVA F-Score. `Credit_History` came out with an F-Score of 133.8 — roughly 14x higher than the next feature. Eight features with p-value > 0.38 were dropped from the final model.

### 2. Baseline Models

Three algorithms were tested, each with and without `StandardScaler`:

| Model | Setup | Accuracy | ROC-AUC | Class 0 Recall |
|-------|-------|----------|---------|----------------|
| Logistic Regression | + Normalization | 0.8495 | 0.8017 | 0.55 |
| KNN | + Normalization | 0.8495 | 0.8198 | 0.59 |
| ANN | + Normalization | 0.8387 | 0.8147 | 0.55 |

Normalization consistently helped across all three models. Without it, KNN especially degraded. All subsequent work used normalized features.

The problem: Class 0 Recall (catching defaulters) was stuck at 0.55–0.59. That means roughly half of high-risk applicants were being approved. Not acceptable.

### 3. Optimization — Two Approaches Tested

**Method 1: Imbalance Handling**

Tried `class_weight='balanced'`, SMOTE, and SMOTETomek on all three models.

Interesting finding: all three LR configurations (class_weight, SMOTE, SMOTETomek) produced identical confusion matrices. The dataset is small enough and the decision boundary simple enough that resampling added no real benefit. Class 0 Recall improved to 0.724, but Recall on Class 1 dropped from 0.969 to 0.844, and false rejections went from 2 to 10.

**Method 2: Threshold Tuning + Feature Selection**

Instead of touching the training data, the decision threshold was optimized using a sweep from 0.1 to 0.9. Three feature sets were compared (all features, manually selected, SelectKBest top-8) across two optimization strategies (maximize F1 for Class 0, or balance both recalls).

Best result: **Manual feature selection + balanced strategy**, threshold = 0.67, score = 0.8050.

Same Class 0 Recall as Method 1 (0.724), but Class 1 Recall stayed at 0.906 and false rejections were only 6 vs 10. No resampling needed.

### 4. Final Model

```
Algorithm:          Logistic Regression
Features:           10 manually selected (from 18 engineered)
Preprocessing:      StandardScaler
Decision threshold: 0.67
Data split:         65% train / 20% validation / 15% test
```

---

## Results

**Test set performance (n=93):**

| Metric | Value |
|--------|-------|
| Accuracy | 0.86 |
| ROC-AUC | 0.87 |
| Recall — Class 0 (Defaulters) | 0.72 ↑ from 0.55 baseline |
| Recall — Class 1 (Eligible) | 0.91 |
| False Positives (defaulters approved) | 8 |
| False Negatives (eligible rejected) | 6 |

**Confusion matrix at threshold = 0.67:**

```
                   Predicted: Reject   Predicted: Approve
Actual: Reject          21 ✓                 8 ✗
Actual: Approve          6 ✗                58 ✓
```

---

## Key Findings

**Credit history dominates everything.** F-Score of 133.8 vs 9.08 for the second feature. In a real deployment, this would probably serve as a hard pre-filter before the model even runs.

**Normalization matters more than model choice.** All three models performed similarly once normalized. Without it, KNN fell apart. The algorithm matters less than the preprocessing here.

**SMOTE didn't help.** On this dataset, all three LR balancing methods converged to the same confusion matrix. If you're working with a similarly small, low-dimensional dataset, it's worth checking whether resampling is actually doing anything before adding the complexity.

**Threshold tuning is underrated.** Moving the threshold from 0.5 to 0.67 gave the same defaulter detection improvement as SMOTE, with better overall balance and zero added pipeline complexity. This should probably be tried before reaching for resampling.

**Risk Score was a red herring.** Despite being an engineered feature designed to capture risk, it had an F-Score of 0.51 (p=0.476) and was dropped. Feature engineering doesn't always go the way you expect.

---
