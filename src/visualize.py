import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve
from sklearn.metrics import recall_score

from src.optimize import find_optimal_threshold


# EDA

def plot_correlation_heatmap(df: pd.DataFrame, save_path: str | None = None):
    numeric = df.select_dtypes(include='number')
    corr    = numeric.corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f',
                linewidths=0.5, cbar=True)
    plt.title('Correlation Matrix Heatmap', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_feature_importance(scores: pd.DataFrame, strong_features: list,
                             save_path: str | None = None):
    colors = ['#2ecc71' if f in strong_features else '#e74c3c'
              for f in scores['Feature']]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(scores['Feature'][::-1], scores['F-Score'][::-1],
            color=colors[::-1], edgecolor='black', height=0.7)
    ax.axvline(x=1.0, color='navy', linestyle='--', alpha=0.5, label='F-Score = 1.0')
    ax.set_xlabel('F-Score')
    ax.set_title('Feature Importance — ANOVA F-Score\n(Green = keep, Red = drop)',
                 fontweight='bold')
    ax.legend(fontsize=9)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# Imbalance handling

def plot_confusion_matrices(results: list[dict], save_path: str | None = None):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, r in enumerate(results):
        sns.heatmap(
            r['confusion_matrix'],
            annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pred: Default', 'Pred: Eligible'],
            yticklabels=['True: Default', 'True: Eligible'],
            ax=axes[i],
        )
        axes[i].set_title(r['label'], fontsize=9, fontweight='bold')
        axes[i].set_ylabel('Actual')
        axes[i].set_xlabel('Predicted')

    plt.suptitle('Confusion Matrices — Imbalance Handling Comparison',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_recall0_comparison(results: list[dict], baseline: float = 0.59,
                             save_path: str | None = None):
    labels    = [r['label'] for r in results]
    recall_0s = [r['recall_0'] for r in results]
    colors    = ['#d9534f' if 'Baseline' in l else '#5cb85c' for l in labels]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(labels, recall_0s, color=colors, edgecolor='black', height=0.6)
    ax.axvline(x=baseline, color='gray', linestyle='--',
               label=f'Champion Baseline ({baseline})')
    ax.set_xlabel('Class 0 Recall (Defaulter Detection Rate)', fontsize=11)
    ax.set_title('Class 0 Recall Across Resampling Strategies', fontsize=12, fontweight='bold')
    ax.legend()

    for bar, val in zip(bars, recall_0s):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# Threshold / feature selection

def plot_threshold_analysis(configs: list[tuple], y_true,
                             save_path: str | None = None):
    """
    Two rows of subplots:
        top    — Precision-Recall curve (Class 0) per feature variant
        bottom — Recall_0 vs Recall_1 sweep across thresholds
    """
    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    for col, (name, proba) in enumerate(configs):

        # PR curve
        ax_pr = fig.add_subplot(gs[0, col])
        prec, rec, thr = precision_recall_curve(y_true, 1 - proba, pos_label=0)
        t_opt, _ = find_optimal_threshold(y_true, proba, strategy='balanced')
        idx = np.searchsorted(thr[::-1], 1 - t_opt)

        ax_pr.plot(rec, prec, color='steelblue', lw=2, label='PR Curve (Class 0)')
        ax_pr.axvline(x=rec[idx], color='red', linestyle='--', alpha=0.7,
                      label=f'Optimal T={t_opt:.2f}')
        ax_pr.fill_between(rec, prec, alpha=0.15, color='steelblue')
        ax_pr.set_xlabel('Recall (Class 0)')
        ax_pr.set_ylabel('Precision (Class 0)')
        ax_pr.set_title(f'PR Curve — {name}', fontweight='bold')
        ax_pr.legend(fontsize=8)
        ax_pr.grid(True, alpha=0.3)

        # Recall sweep
        ax_rc = fig.add_subplot(gs[1, col])
        thrs  = np.arange(0.1, 0.9, 0.02)
        r0s, r1s = [], []

        for t in thrs:
            yp = (proba >= t).astype(int)
            r0s.append(recall_score(y_true, yp, pos_label=0, zero_division=0))
            r1s.append(recall_score(y_true, yp, pos_label=1, zero_division=0))

        ax_rc.plot(thrs, r0s, color='#e74c3c', lw=2, label='Recall Class 0')
        ax_rc.plot(thrs, r1s, color='#2ecc71', lw=2, label='Recall Class 1')
        ax_rc.axvline(x=0.50, color='gray', linestyle=':', alpha=0.7, label='Default T=0.50')
        ax_rc.axvline(x=t_opt, color='orange', linestyle='--',
                      label=f'Balanced T={t_opt:.2f}')
        ax_rc.set_xlabel('Threshold')
        ax_rc.set_ylabel('Recall')
        ax_rc.set_title(f'Recall vs Threshold — {name}', fontweight='bold')
        ax_rc.legend(fontsize=8)
        ax_rc.grid(True, alpha=0.3)
        ax_rc.set_ylim(0, 1.05)

    fig.suptitle('Threshold Optimization & Feature Selection Analysis',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# Champion models — baseline evaluation on test set (before optimisation)

# one fixed color per model so all 4 plots stay visually consistent
_CHAMPION_COLORS = {
    'LR_WithNorm':  '#3b82f6',   # blue
    'KNN_WithNorm': '#f59e0b',   # amber — our champion
    'ANN_WithNorm': '#10b981',   # green
}


def plot_champion_confusion_matrices(model_outputs: dict, y_test,
                                     save_path: str | None = None):
    """
    1 row * 3 cols — one confusion matrix per champion model.
    Recall₀ and Recall₁ are shown in each subplot title so the
    class-imbalance problem is immediately visible.
    """
    from sklearn.metrics import confusion_matrix

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Confusion Matrices — Final Test Set',
                 fontsize=14, fontweight='bold', y=1.02)

    for ax, (name, out) in zip(axes, model_outputs.items()):
        cm = confusion_matrix(y_test, out['y_pred'])
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Pred: Default', 'Pred: Eligible'],
            yticklabels=['True: Default', 'True: Eligible'],
            linewidths=0.5, linecolor='gray',
        )
        r0 = cm[0, 0] / cm[0].sum()
        r1 = cm[1, 1] / cm[1].sum()
        title = ('Best Model ' if name == 'KNN_WithNorm' else '') + name
        ax.set_title(f'{title}\nRecall₀={r0:.2f}  Recall₁={r1:.2f}',
                     fontsize=10, fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_champion_roc_curves(model_outputs: dict, y_test,
                             save_path: str | None = None):
    """All 3 models on a single ROC chart — easier to compare AUC at a glance."""
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, out in model_outputs.items():
        fpr, tpr, _ = roc_curve(y_test, out['proba'])
        auc = roc_auc_score(y_test, out['proba'])
        label = f"{'Best Model ' if name == 'KNN_WithNorm' else ''}{name}  (AUC={auc:.4f})"
        ax.plot(fpr, tpr, lw=2.5, color=_CHAMPION_COLORS[name], label=label)

    ax.plot([0, 1], [0, 1], '--', color='#94a3b8', lw=1.5, label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.05, color='gray')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — All Champion Models', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_champion_threshold_effect(model_outputs: dict, y_test,
                                   save_path: str | None = None):
    """
    Recall₀ vs Recall₁ sweep for each model — shows *why* the default
    threshold of 0.50 is problematic and where 0.67 sits.
    """
    thresholds = np.arange(0.05, 0.95, 0.02)
    fig, axes  = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    fig.suptitle('Threshold Effect — Recall Trade-off per Model',
                 fontsize=14, fontweight='bold')

    for ax, (name, out) in zip(axes, model_outputs.items()):
        proba = out['proba']
        r0s, r1s = [], []

        for t in thresholds:
            yp = (proba >= t).astype(int)
            r0s.append(recall_score(y_test, yp, pos_label=0, zero_division=0))
            r1s.append(recall_score(y_test, yp, pos_label=1, zero_division=0))

        ax.plot(thresholds, r0s, color='#ef4444', lw=2, label='Recall — Defaulters (Class 0)')
        ax.plot(thresholds, r1s, color='#22c55e', lw=2, label='Recall — Eligible (Class 1)')
        ax.axvline(x=0.50, color='#94a3b8', linestyle=':', lw=1.5, label='Default T=0.50')
        ax.axvline(x=0.67, color='#f97316', linestyle='--', lw=1.5, label='Optimized T=0.67')

        title = ('Best Model ' if name == 'KNN_WithNorm' else '') + name
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('Threshold', fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        if ax is axes[0]:
            ax.set_ylabel('Recall', fontsize=10)
        ax.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_champion_probability_distribution(model_outputs: dict, y_test,
                                           save_path: str | None = None):
    """
    Predicted probability histograms split by actual class.
    Separation between the two humps indicates how confident the model is.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    fig.suptitle('Predicted Probability Distribution by Class',
                 fontsize=14, fontweight='bold')

    for ax, (name, out) in zip(axes, model_outputs.items()):
        proba = out['proba']
        ax.hist(proba[y_test == 0], bins=20, alpha=0.65,
                color='#ef4444', label='Class 0 — Defaulters', edgecolor='white')
        ax.hist(proba[y_test == 1], bins=20, alpha=0.65,
                color='#22c55e', label='Class 1 — Eligible', edgecolor='white')
        ax.axvline(x=0.50, color='#94a3b8', linestyle=':', lw=1.5, label='Default T=0.50')
        ax.axvline(x=0.67, color='#f97316', linestyle='--', lw=2, label='Optimized T=0.67')

        title = ('Best Model ' if name == 'KNN_WithNorm' else '') + name
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('Predicted Probability (Class 1)', fontsize=10)
        ax.grid(True, alpha=0.3)
        if ax is axes[0]:
            ax.set_ylabel('Count', fontsize=10)
        ax.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_all_champion_diagnostics(model_outputs: dict, y_test,
                                  save_dir: str = 'outputs/'):
    """Convenience wrapper — saves all 4 champion-model plots in one call."""
    plot_champion_confusion_matrices(
        model_outputs, y_test,
        save_path=f'{save_dir}plot1_confusion_matrices.png')
    plot_champion_roc_curves(
        model_outputs, y_test,
        save_path=f'{save_dir}plot2_roc_curves.png')
    plot_champion_threshold_effect(
        model_outputs, y_test,
        save_path=f'{save_dir}plot3_threshold_effect.png')
    plot_champion_probability_distribution(
        model_outputs, y_test,
        save_path=f'{save_dir}plot4_probability_distribution.png')

    print('All 4 plots saved:')
    for i, name in enumerate([
        'plot1_confusion_matrices.png',
        'plot2_roc_curves.png',
        'plot3_threshold_effect.png',
        'plot4_probability_distribution.png',
    ], 1):
        print(f'   {save_dir}{name}')


# Final model

def plot_final_model(y_test, y_pred, proba, threshold: float = 0.67,
                     save_path_prefix: str | None = None):
    """
    Four plots for the final production model:
        1. Confusion matrix
        2. ROC curve
        3. Threshold effect (recall sweep)
        4. Probability distribution by class
    """
    from sklearn.metrics import confusion_matrix as cm_fn

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1 — Confusion matrix
    ax = axes[0, 0]
    sns.heatmap(cm_fn(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
                xticklabels=['Reject', 'Approve'],
                yticklabels=['Reject', 'Approve'], ax=ax)
    ax.set_title(f'Confusion Matrix @ threshold={threshold}', fontweight='bold')

    # 2 — ROC curve
    ax = axes[0, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, lw=2, label=f'AUC = {auc:.3f}')
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3 — Threshold effect
    ax = axes[1, 0]
    thrs  = np.arange(0.1, 0.9, 0.02)
    r0s, r1s = [], []
    for t in thrs:
        yp = (proba >= t).astype(int)
        r0s.append(recall_score(y_test, yp, pos_label=0))
        r1s.append(recall_score(y_test, yp, pos_label=1))

    ax.plot(thrs, r0s, label='Recall — Defaulters (Class 0)', color='#e74c3c', lw=2)
    ax.plot(thrs, r1s, label='Recall — Eligible (Class 1)',   color='#2ecc71', lw=2)
    ax.axvline(x=threshold, color='red', linestyle='--', label=f'Chosen = {threshold}')
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Recall')
    ax.set_title('Threshold Effect', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4 — Probability distribution
    ax = axes[1, 1]
    ax.hist(proba[y_test == 0], bins=30, alpha=0.6, label='Defaulters',  color='#e74c3c')
    ax.hist(proba[y_test == 1], bins=30, alpha=0.6, label='Eligible',    color='#2ecc71')
    ax.axvline(x=threshold, color='red', linestyle='--', label=f'Threshold={threshold}')
    ax.set_xlabel('Predicted Probability (Class 1)')
    ax.set_ylabel('Count')
    ax.set_title('Probability Distribution by Class', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('Final Model — Production Diagnostics', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path_prefix:
        plt.savefig(f'{save_path_prefix}_final_model.png', dpi=150)
    plt.show()
