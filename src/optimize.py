import numpy as np
import pandas as pd
from collections import Counter

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, recall_score,
)

from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek


# Method 1 — Imbalance handling

def resample_data(X_train: np.ndarray, y_train: pd.Series) -> dict:
    """
    Apply SMOTE and SMOTETomek to the scaled training data.
    Returns a dict so the caller can pick whichever variant they want.
    """
    smote = SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=42)
    smote_tomek = SMOTETomek(random_state=42)

    X_smote,    y_smote    = smote.fit_resample(X_train, y_train)
    X_smotetmk, y_smotetmk = smote_tomek.fit_resample(X_train, y_train)

    print('\nClass distribution after resampling:')
    for tag, y_res in [('SMOTE', y_smote), ('SMOTETomek', y_smotetmk)]:
        c = Counter(y_res)
        print(f'  [{tag}]  Class 0: {c[0]}  |  Class 1: {c[1]}')

    return {
        'original':    (X_train,    y_train),
        'smote':       (X_smote,    y_smote),
        'smote_tomek': (X_smotetmk, y_smotetmk),
    }


def evaluate_model(model, X_tr, y_tr, X_te, y_te, label: str) -> dict:
    """
    Train a model and collect the metrics we actually care about —
    especially recall_0 since that's the whole point of this module.
    """
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    report  = classification_report(y_te, y_pred, output_dict=True)

    return {
        'label':            label,
        'accuracy':         report['accuracy'],
        'precision_1':      report['1']['precision'],
        'recall_1':         report['1']['recall'],
        'f1_1':             report['1']['f1-score'],
        'recall_0':         report['0']['recall'],   # the metric we're trying to lift
        'roc_auc':          roc_auc_score(y_te, y_proba),
        'y_pred':           y_pred,
        'confusion_matrix': confusion_matrix(y_te, y_pred),
    }


def run_imbalance_experiments(X_train, y_train, X_test, y_test) -> list[dict]:
    """
    Run all six imbalance-handling configurations and return a list of
    result dicts (one per model/strategy combo).
    """
    splits = resample_data(X_train, y_train)

    X_orig,    y_orig    = splits['original']
    X_smote,   y_smote   = splits['smote']
    X_smotetmk,y_smotetmk= splits['smote_tomek']

    experiments = [
        (LogisticRegression(max_iter=1000, random_state=42),
         X_orig, y_orig, "LR — Baseline (No Resampling)"),

        (LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
         X_orig, y_orig, "LR — class_weight='balanced'"),

        (LogisticRegression(max_iter=1000, random_state=42),
         X_smote, y_smote, "LR — SMOTE"),

        (LogisticRegression(max_iter=1000, random_state=42),
         X_smotetmk, y_smotetmk, "LR — SMOTETomek"),

        (KNeighborsClassifier(n_neighbors=5),
         X_smote, y_smote, "KNN — SMOTE"),

        (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
         X_smotetmk, y_smotetmk, "ANN — SMOTETomek"),
    ]

    results = []
    for model, X_tr, y_tr, label in experiments:
        results.append(evaluate_model(model, X_tr, y_tr, X_test, y_test, label))

    return results


def summarise_imbalance_results(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        'Model':       r['label'],
        'Accuracy':    round(r['accuracy'], 4),
        'Precision_1': round(r['precision_1'], 4),
        'Recall_1':    round(r['recall_1'], 4),
        'F1_1':        round(r['f1_1'], 4),
        'ROC_AUC':     round(r['roc_auc'], 4),
        'Recall_0':    round(r['recall_0'], 4),
    } for r in results])


# Method 2 — Threshold optimisation

def find_optimal_threshold(y_true, y_proba, strategy: str = 'balanced') -> tuple[float, float]:
    """
    Sweep thresholds from 0.10 to 0.90 and pick the one that maximises
    the chosen strategy score.

    Strategies:
        'f1_class0' — maximise F1 for the defaulter class
        'balanced'  — harmonic mean of Recall_0 and Recall_1 (our final pick)
        'recall0_min' — highest accuracy where Recall_0 >= 0.75
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_thresh, best_score = 0.5, -np.inf

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)

        if strategy == 'f1_class0':
            score = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

        elif strategy == 'recall0_min':
            r0 = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
            score = float(np.mean(y_true == y_pred)) if r0 >= 0.75 else -1.0

        elif strategy == 'balanced':
            r0 = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
            r1 = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
            score = 2 * r0 * r1 / (r0 + r1 + 1e-9)

        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")

        if score > best_score:
            best_score  = score
            best_thresh = t

    return best_thresh, best_score


def run_threshold_experiments(
    configs: list[tuple],   # [(label, proba_array), ...]
    y_true,
    strategies: list[str] = ('f1_class0', 'balanced'),
) -> pd.DataFrame:
    """
    For each (feature-set, strategy) combination, find the optimal threshold
    and report the before/after Recall_0.
    Returns a summary DataFrame.
    """
    rows = []
    print('=' * 60)
    print('THRESHOLD OPTIMIZATION RESULTS')
    print('=' * 60)

    for name, proba in configs:
        for strategy in strategies:
            thresh, score = find_optimal_threshold(y_true, proba, strategy=strategy)

            y_default   = (proba >= 0.50).astype(int)
            y_optimised = (proba >= thresh).astype(int)

            r_default   = classification_report(y_true, y_default,   output_dict=True)
            r_optimised = classification_report(y_true, y_optimised, output_dict=True)

            rows.append({
                'Features':             name,
                'Strategy':             strategy,
                'Threshold':            round(thresh, 2),
                'Recall_0 (Default=0.5)': round(r_default['0']['recall'], 3),
                'Recall_0 (Optimized)':   round(r_optimised['0']['recall'], 3),
                'Accuracy':             round(r_optimised['accuracy'], 3),
                'ROC_AUC':              round(roc_auc_score(y_true, proba), 3),
            })

            print(f'\n  [{name}] Strategy: {strategy}')
            print(f'    Best Threshold : {thresh:.2f}  |  Score: {score:.4f}')
            print(f'    Recall_0 @ 0.50: {r_default["0"]["recall"]:.3f}')
            print(f'    Recall_0 @ {thresh:.2f}: {r_optimised["0"]["recall"]:.3f}  <- improvement')

    return pd.DataFrame(rows)
