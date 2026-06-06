import numpy as np
import pandas as pd
import joblib

# from src.features import WEAK_FEATURES


# Features kept after dropping the weak ones — order matters for the scaler
STRONG_FEATURES = None   # resolved at load time from the saved scaler


THRESHOLD = 0.67   # optimised via balanced strategy (Manual Select, score=0.8050)


def load_artifacts(model_path: str, scaler_path: str):
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict(
    X_raw: pd.DataFrame,
    model,
    scaler,
    threshold: float = THRESHOLD,
) -> pd.DataFrame:
    """
    Run inference on raw feature data.

    X_raw should already have weak features dropped — i.e. it contains
    only the STRONG_FEATURES columns in any order.

    Returns a DataFrame with three columns:
        decision     — 'Approved' or 'Rejected'
        probability  — P(eligible) before thresholding
        risk_level   — Low / Medium / High based on probability bands
    """
    X_scaled = scaler.transform(X_raw)
    proba    = model.predict_proba(X_scaled)[:, 1]
    preds    = (proba >= threshold).astype(int)

    risk = np.where(proba >= 0.75, 'Low', np.where(proba >= threshold, 'Medium', 'High'))

    return pd.DataFrame({
        'decision':    np.where(preds == 1, 'Approved', 'Rejected'),
        'probability': proba.round(4),
        'risk_level':  risk,
    })


def predict_single(applicant: dict, model, scaler, threshold: float = THRESHOLD) -> dict:
    """
    Convenience wrapper for a single applicant passed as a plain dict.
    Keys must match the STRONG_FEATURES list.
    """
    df = pd.DataFrame([applicant])
    result = predict(df, model, scaler, threshold)
    return result.iloc[0].to_dict()
