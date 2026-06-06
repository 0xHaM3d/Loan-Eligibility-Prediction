import pandas as pd
# import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif


# Features that turned out weak in ANOVA — p-value > 0.38 in our analysis
WEAK_FEATURES = [
    'ApplicantIncome',       # p=0.955 — almost no signal
    'LoanAmount',            # p=0.847
    'Total_Income',          # p=0.705
    'Gender_encoded',        # p=0.491
    'Risk_Score',            # p=0.476 — surprisingly weak despite the name
    'CoapplicantIncome',     # p=0.422
    'EMI',                   # p=0.399
    'Self_Employed_encoded', # p=0.387
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add financial ratio and composite risk features on top of the
    cleaned frame. Returns a new DataFrame — original is untouched.
    """
    df = df.copy()

    # total household income is more meaningful than applicant alone
    df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']

    # how big is the loan relative to what the applicant earns?
    df['Loan_to_Income_Ratio'] = df['LoanAmount'] / (df['ApplicantIncome'] + 1)

    # rough monthly repayment proxy
    df['EMI'] = df['LoanAmount'] / df['Loan_Amount_Term']

    # monthly debt burden as share of total income
    df['EMI_to_Income_Ratio'] = df['EMI'] / (df['Total_Income'] + 1)

    # composite risk: credit history weighted most, debt ratio inverted, marital stability bonus
    df['Risk_Score'] = (
        df['Credit_History'] * 2
        + (1 / (df['Loan_to_Income_Ratio'] + 0.01))
        + df['Married_encoded']
    )

    # income spread across dependents
    df['Income_per_Dependent'] = df['Total_Income'] / (df['Dependents'] + 1)

    return df


def get_strong_features(df: pd.DataFrame) -> list[str]:
    """Return the list of features after dropping known weak ones."""
    all_features = [c for c in df.columns if c != 'Loan_Status_encoded']
    return [f for f in all_features if f not in WEAK_FEATURES]


def compute_f_scores(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Run ANOVA F-Score on all features and return a sorted DataFrame.
    Useful for verifying that the manual weak-feature list is still valid
    when data changes.
    """
    selector = SelectKBest(score_func=f_classif, k='all')
    selector.fit(X, y)

    scores = pd.DataFrame({
        'Feature': X.columns,
        'F-Score': selector.scores_,
        'P-Value': selector.pvalues_,
    }).sort_values('F-Score', ascending=False).reset_index(drop=True)

    return scores


def select_kbest(X: pd.DataFrame, y: pd.Series, k: int = 8) -> pd.DataFrame:
    """Wrapper around SelectKBest — returns a DataFrame with selected columns."""
    selector = SelectKBest(score_func=f_classif, k=k)
    arr = selector.fit_transform(X, y)
    selected = [X.columns[i] for i, kept in enumerate(selector.get_support()) if kept]
    return pd.DataFrame(arr, columns=selected)
