import pandas as pd
# import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)


# Splits

def split_data(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """
    65% train / 20% val / 15% test — stratified on y.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.35, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(15 / 35), stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def split_and_scale(X: pd.DataFrame, y: pd.Series, test_size: float = 0.15, random_state: int = 42):
    """
    Simple two-way split with StandardScaler.
    Returns scaled arrays + the fitted scaler (needed for inference).
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    return X_tr_s, X_te_s, y_tr, y_te, scaler


# Shared scoring dict for GridSearchCV

SCORING = {
    'accuracy':  'accuracy',
    'precision': 'precision',
    'recall':    'recall',
    'f1':        'f1',
    'roc_auc':   'roc_auc',
}


# Logistic Regression

def build_lr_pipelines() -> dict:
    return {
        'NoNorm': Pipeline([
            ('selector',   SelectKBest(score_func=f_classif, k=5)),
            ('classifier', LogisticRegression(random_state=42, max_iter=10000)),
        ]),
        'WithNorm': Pipeline([
            ('scaler',     StandardScaler()),
            ('selector',   SelectKBest(score_func=f_classif, k=5)),
            ('classifier', LogisticRegression(random_state=42, max_iter=10000)),
        ]),
    }


LR_PARAM_GRID = [
    {
        'classifier__solver':   ['saga'],
        'classifier__l1_ratio': [0.0, 1.0],
        'classifier__C':        [0.01, 0.1, 1, 10, 100],
    },
    {'classifier__solver': ['liblinear']},
]


# KNN

def build_knn_pipelines() -> dict:
    return {
        'NoNorm': Pipeline([
            ('selector',   SelectKBest(score_func=f_classif, k=5)),
            ('classifier', KNeighborsClassifier()),
        ]),
        'WithNorm': Pipeline([
            ('scaler',     StandardScaler()),
            ('selector',   SelectKBest(score_func=f_classif, k=5)),
            ('classifier', KNeighborsClassifier()),
        ]),
    }


KNN_PARAM_GRID = {
    'classifier__n_neighbors': [3, 5, 7, 9, 12],
    'classifier__weights':     ['uniform', 'distance'],
    'classifier__metric':      ['euclidean', 'manhattan'],
}


# ANN

def build_ann_pipelines() -> dict:
    return {
        'NoNorm': Pipeline([
            ('selector',   SelectKBest(score_func=f_classif, k=5)),
            ('classifier', MLPClassifier(random_state=42, max_iter=2000)),
        ]),
        'WithNorm': Pipeline([
            ('scaler',     StandardScaler()),
            ('selector',   SelectKBest(score_func=f_classif, k=5)),
            ('classifier', MLPClassifier(random_state=42, max_iter=2000)),
        ]),
    }


ANN_PARAM_GRID = {
    'classifier__hidden_layer_sizes': [(30,), (50,), (50, 25)],
    'classifier__activation':         ['relu', 'tanh'],
    'classifier__learning_rate':      ['constant', 'adaptive'],
    'classifier__alpha':              [0.0001, 0.001, 0.01],
}


# Generic grid-search runner

def run_grid_search(
    pipelines: dict,
    param_grid,
    X_train, y_train,
    X_val,   y_val,
    label: str = '',
) -> tuple[dict, dict]:
    """
    Runs GridSearchCV for each pipeline variant, validates on X_val,
    and returns (best_models, validation_metrics) dicts keyed by variant name.
    """
    best_models = {}
    val_metrics = {}

    for name, pipeline in pipelines.items():
        print('=' * 60)
        print(f'\n{label} [{name}] running grid search...\n')

        gs = GridSearchCV(
            pipeline, param_grid,
            cv=5, scoring=SCORING,
            refit='roc_auc',
            return_train_score=False,
            n_jobs=-1,
        )
        gs.fit(X_train, y_train)

        best = gs.best_estimator_
        best_models[name] = best

        print(f'  Best params : {gs.best_params_}')
        print(f'  Best CV AUC : {gs.best_score_:.4f}')

        y_pred = best.predict(X_val)
        y_prob = best.predict_proba(X_val)[:, 1]

        metrics = {
            'accuracy':  accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, zero_division=0),
            'recall':    recall_score(y_val, y_pred, zero_division=0),
            'f1':        f1_score(y_val, y_pred, zero_division=0),
            'roc_auc':   roc_auc_score(y_val, y_prob),
        }
        val_metrics[name] = metrics

        print(f'\n  Validation [{name}]:')
        for k, v in metrics.items():
            print(f'    {k.capitalize()}: {v:.4f}')
        print('\n  Classification Report:')
        print(classification_report(y_val, y_pred, zero_division=0))

    return best_models, val_metrics


# Test-set evaluation

def evaluate_on_test(models: dict, X_test, y_test) -> pd.DataFrame:
    """
    Run each model in `models` against the held-out test set.
    Returns a DataFrame with one row per model.
    """
    records = {}
    print('=' * 60)
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy':  accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall':    recall_score(y_test, y_pred, zero_division=0),
            'f1':        f1_score(y_test, y_pred, zero_division=0),
            'roc_auc':   roc_auc_score(y_test, y_prob),
        }
        records[name] = metrics

        print(f'\n--- {name} | Final Test Performance ---')
        for k, v in metrics.items():
            print(f'  {k.capitalize()}: {v:.4f}')
        print(classification_report(y_test, y_pred, zero_division=0))

    return pd.DataFrame(records).T
