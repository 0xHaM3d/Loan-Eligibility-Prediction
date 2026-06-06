"""
Steps:
    1. Preprocessing
    2. Feature engineering + F-Score analysis
    3. Baseline models (LR, KNN, ANN) with grid search
    4. Test-set evaluation of champion models
    5. Method 1: imbalance handling
    6. Method 2: threshold tuning
    7. Save final model artefacts
"""

import joblib
# import pandas as pd

from src.preprocessing import run_preprocessing
from src.features import engineer_features, get_strong_features, compute_f_scores, select_kbest
from src.train import (
    split_data, split_and_scale,
    build_lr_pipelines, LR_PARAM_GRID,
    build_knn_pipelines, KNN_PARAM_GRID,
    build_ann_pipelines, ANN_PARAM_GRID,
    run_grid_search, evaluate_on_test,
)
from src.logger import Logger
from src.optimize import (
    run_imbalance_experiments, summarise_imbalance_results,
    run_threshold_experiments,
)
from src.visualize import (
    plot_correlation_heatmap, plot_feature_importance,
    plot_confusion_matrices, plot_recall0_comparison,
    plot_threshold_analysis, plot_final_model,
    plot_all_champion_diagnostics,
)

# paths 
RAW_DATA    = 'data/loan.csv'
CLEAN_DATA  = 'data/cleaned_data.pkl'
ENG_DATA    = 'data/df_engineered.pkl'
MODEL_OUT   = 'models/loan_model.pkl'
SCALER_OUT  = 'models/loan_scaler.pkl'
PLOTS_DIR   = 'outputs/'
LOG_PATH    = 'outputs/run_log.txt'


def main():

    # make sure output directories exist before anything tries to write to them
    import os
    os.makedirs('data',    exist_ok=True)
    os.makedirs('models',  exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    log = Logger(LOG_PATH)

    # 1. Preprocessing
    log.section('1/6  preprocessing')
    log.print('[1/6] Preprocessing...')
    df_clean = run_preprocessing(RAW_DATA, save_path=CLEAN_DATA)
    plot_correlation_heatmap(df_clean, save_path=f'{PLOTS_DIR}correlation_heatmap.png')

    # 2. Feature engineering
    log.section('2/6  feature engineering')
    log.print('[2/6] Engineering features...')
    df_eng = engineer_features(df_clean)
    df_eng.to_pickle(ENG_DATA)

    X_eng = df_eng.drop(columns=['Loan_Status_encoded'])
    y_eng = df_eng['Loan_Status_encoded']

    scores = compute_f_scores(X_eng, y_eng)
    log.print('\n=== Feature F-Scores ===')
    log.print(scores.to_string())

    strong_features = get_strong_features(df_eng)
    plot_feature_importance(scores, strong_features,
                            save_path=f'{PLOTS_DIR}feature_importance.png')

    # 3. Baseline grid-search
    log.section('3/6  baseline models')
    log.print('[3/6] Training baseline models...')

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_eng, y_eng)

    lr_models,  lr_val  = run_grid_search(build_lr_pipelines(),  LR_PARAM_GRID,
                                          X_train, y_train, X_val, y_val, label='LR')
    knn_models, knn_val = run_grid_search(build_knn_pipelines(), KNN_PARAM_GRID,
                                          X_train, y_train, X_val, y_val, label='KNN')
    ann_models, ann_val = run_grid_search(build_ann_pipelines(), ANN_PARAM_GRID,
                                          X_train, y_train, X_val, y_val, label='ANN')

    # 4. Test-set evaluation
    log.section('4/6  test-set evaluation')
    log.print('[4/6] Evaluating champion models on test set...')
    champions = {
        'LR_WithNorm':  lr_models['WithNorm'],
        'KNN_WithNorm': knn_models['WithNorm'],
        'ANN_WithNorm': ann_models['WithNorm'],
    }
    test_results = evaluate_on_test(champions, X_test, y_test)
    log.print('\n=== Final Test Set Comparison ===')
    log.print(test_results.to_string())

    # collect proba + y_pred for the 4 baseline diagnostic plots
    # import numpy as np
    model_outputs = {}
    for name, model in champions.items():
        model_outputs[name] = {
            'proba':  model.predict_proba(X_test)[:, 1],
            'y_pred': model.predict(X_test),
        }
    plot_all_champion_diagnostics(model_outputs, y_test, save_dir=PLOTS_DIR)

    # 5. Method 1 — imbalance handling
    log.section('5/6  imbalance handling')
    log.print('[5/6] Running imbalance handling experiments...')

    X_m1_train, X_m1_test, y_m1_train, y_m1_test, _ = split_and_scale(
        df_eng[strong_features], y_eng, test_size=0.15
    )
    imb_results = run_imbalance_experiments(X_m1_train, y_m1_train,
                                             X_m1_test,  y_m1_test)
    log.print(summarise_imbalance_results(imb_results).to_string(index=False))
    plot_confusion_matrices(imb_results,
                            save_path=f'{PLOTS_DIR}confusion_matrices_imbalance.png')
    plot_recall0_comparison(imb_results,
                            save_path=f'{PLOTS_DIR}recall0_comparison.png')

    # 6. Method 2 — threshold tuning
    log.section('6/6  threshold tuning')
    log.print('[6/6] Running threshold tuning experiments...')

    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    # from src.features import WEAK_FEATURES

    X_full   = X_eng
    X_manual = df_eng[strong_features]
    X_kbest  = select_kbest(X_full, y_eng, k=8)

    def _fit_lr(X_tr, y_tr, X_te):
        sc = StandardScaler()
        m  = LR(max_iter=1000, random_state=42)
        m.fit(sc.fit_transform(X_tr), y_tr)
        return m.predict_proba(sc.transform(X_te))[:, 1], m, sc

    # reuse the same 85/15 split for all three variants
    def _split(X):
        return train_test_split(X, y_eng, test_size=0.15, stratify=y_eng, random_state=42)

    Xf_tr, Xf_te, yf_tr, yf_te = _split(X_full)
    Xm_tr, Xm_te, ym_tr, ym_te = _split(X_manual)
    Xk_tr, Xk_te, yk_tr, yk_te = _split(X_kbest)

    proba_full,   model_full,   _             = _fit_lr(Xf_tr, yf_tr, Xf_te)
    proba_manual, model_manual, scaler_manual = _fit_lr(Xm_tr, ym_tr, Xm_te)
    proba_kbest,  model_kbest,  _             = _fit_lr(Xk_tr, yk_tr, Xk_te)

    configs = [
        ('Full Features', proba_full),
        ('Manual Select', proba_manual),
        ('SelectKBest',   proba_kbest),
    ]
    thr_summary = run_threshold_experiments(configs, yf_te)
    log.print(thr_summary.to_string(index=False))

    plot_threshold_analysis(configs, yf_te,
                            save_path=f'{PLOTS_DIR}threshold_analysis.png')

    # Final model — Manual Select + threshold=0.67
    best_threshold = 0.67
    X_fin_tr, X_fin_te, y_fin_tr, y_fin_te, final_scaler = split_and_scale(
        X_manual, y_eng, test_size=0.15
    )
    final_model = LR(max_iter=1000, random_state=42)
    final_model.fit(X_fin_tr, y_fin_tr)

    final_proba = final_model.predict_proba(X_fin_te)[:, 1]
    final_pred  = (final_proba >= best_threshold).astype(int)

    plot_final_model(y_fin_te, final_pred, final_proba,
                     threshold=best_threshold,
                     save_path_prefix=PLOTS_DIR)

    # save artefacts
    joblib.dump(final_model,  MODEL_OUT)
    joblib.dump(final_scaler, SCALER_OUT)
    log.print(f'\nModel saved  -> {MODEL_OUT}')
    log.print(f'Scaler saved -> {SCALER_OUT}')
    log.close()
    log.print('\nDone.')


if __name__ == '__main__':
    main()