import pandas as pd


# Binary encoding maps 
BINARY_MAPS = {
    'Gender':        {'Male': 1, 'Female': 0},
    'Married':       {'Yes': 1, 'No': 0},
    'Self_Employed': {'Yes': 1, 'No': 0},
    'Loan_Status':   {'Y': 1, 'N': 0},
    'Education':     {'Graduate': 1, 'Not Graduate': 0},
}


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN values column by column using the same strategy decided
    during EDA: mode for categoricals, median for skewed numerics.
    Dependents gets a special treatment — single applicants default to 0.
    """
    df = df.copy()

    # categorical columns: just use the mode 
    for col in ['Gender', 'Married', 'Self_Employed', 'Loan_Amount_Term', 'Credit_History']:
        df[col] = df[col].fillna(df[col].mode()[0])

    # LoanAmount is right-skewed so median is safer than mean
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

    # Dependents: '3+' -> 3, then single applicants with NaN -> 0, rest -> median
    df['Dependents'] = df['Dependents'].replace('3+', 3)
    df['Dependents'] = pd.to_numeric(df['Dependents'])

    single_no_deps = (df['Married'] == 'No') & (df['Dependents'].isna())
    df.loc[single_no_deps, 'Dependents'] = 0
    df['Dependents'] = df['Dependents'].fillna(df['Dependents'].median())

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Binary-encode yes/no columns and one-hot encode Property_Area.
    Keeps the original string columns out of the final frame.
    """
    df = df.copy()

    for col, mapping in BINARY_MAPS.items():
        if col in df.columns:
            df[f'{col}_encoded'] = df[col].map(mapping)

    # drop_first=True drops 'Rural' so we end up with Semiurban and Urban dummies
    df = pd.get_dummies(df, columns=['Property_Area'], drop_first=True, dtype=int)

    return df


def build_final_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select only the columns that go into modelling — numerical features,
    binary-encoded flags, OHE property columns, and the target.
    Original string columns are dropped here.
    """
    numerical = [
        'Dependents', 'ApplicantIncome', 'CoapplicantIncome',
        'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
    ]
    binary_encoded = [
        'Gender_encoded', 'Married_encoded', 'Education_encoded',
        'Self_Employed_encoded', 'Loan_Status_encoded',
    ]
    property_cols = [c for c in df.columns if c.startswith('Property_Area_')]

    keep = numerical + binary_encoded + property_cols
    return df[[c for c in keep if c in df.columns]]


def run_preprocessing(raw_path: str, save_path: str | None = None) -> pd.DataFrame:
    """
    Full preprocessing pipeline: load -> impute -> encode -> select columns.
    Optionally pickle the result for the next step.
    """
    df = load_data(raw_path)
    df = impute_missing(df)
    df = encode_features(df)
    df = build_final_frame(df)

    if save_path:
        df.to_pickle(save_path)
        print(f"Saved cleaned data -> {save_path}")

    return df
