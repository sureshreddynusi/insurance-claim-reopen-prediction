import pandas as pd
import numpy as np

# def basic_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Basic feature engineering for insurance incident reopen prediction.
#     Adds numeric and text-based features, and converts Reopened to binary.
#     """
#     df = df.copy()

#     # Amount difference
#     if 'Claim Amount' in df.columns and 'Approved Amount' in df.columns:
#         df['Amount_Diff'] = df['Claim Amount'] - df['Approved Amount']

#     # Fast closure flag
#     if 'Resolution Time (days)' in df.columns:
#         df['Fast_Closure'] = (df['Resolution Time (days)'] < 5).astype(int)

#     # Combine text columns
#     text_cols = []
#     for c in ['Short Description', 'Detailed Description']:
#         if c in df.columns:
#             text_cols.append(c)

#     if text_cols:
#         df['text_all'] = df[text_cols].fillna('').agg(' '.join, axis=1)
#     else:
#         df['text_all'] = ''

#     # Convert Reopened target to 1/0
#     if 'Reopened' in df.columns:
#         df['Reopened'] = df['Reopened'].map({'Yes': 1, 'No': 0})

#     return df



def basic_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal, safe feature engineering:
    - parse dates
    - create days_since_policy_start, claim_month, claim_weekday
    - create text_all by concatenating Short Description and Detailed Description
    - derive approved_ratio and interaction_intensity where possible
    - normalize simple categorical tokens (strip)
    """
    df = df.copy()

    # Date parsing
    for col in ("Policy Start Date", "Claim Date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if "Policy Start Date" in df.columns and "Claim Date" in df.columns:
        df["days_since_policy_start"] = (df["Claim Date"] - df["Policy Start Date"]).dt.days

    if "Claim Date" in df.columns:
        df["claim_month"] = df["Claim Date"].dt.month.fillna(-1).astype(int)
        df["claim_weekday"] = df["Claim Date"].dt.weekday.fillna(-1).astype(int)

    # Text aggregation
    short_col = "Short Description"
    detail_col = "Detailed Description"
    if short_col in df.columns or detail_col in df.columns:
        parts = []
        parts.append(df[short_col].fillna("").astype(str) if short_col in df.columns else pd.Series([""] * len(df)))
        parts.append(df[detail_col].fillna("").astype(str) if detail_col in df.columns else pd.Series([""] * len(df)))
        df["text_all"] = (parts[0] + " " + parts[1]).str.strip().replace("", np.nan).fillna("")

    else:
        # ensure column exists for pipeline
        df["text_all"] = ""

    # Numerical derivations
    if "Approved Amount" in df.columns and "Claim Amount" in df.columns:
        df["approved_ratio"] = df["Approved Amount"].replace({0: np.nan}) / df["Claim Amount"].replace({0: np.nan})
        df["approved_ratio"] = df["approved_ratio"].fillna(0.0)

    if "Number of Interactions" in df.columns and "Resolution Time (days)" in df.columns:
        # avoid division by zero
        rt = df["Resolution Time (days)"].replace({0: 1})
        df["interaction_intensity"] = df["Number of Interactions"].fillna(0) / rt.fillna(1)

    # Simple normalization for object columns
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].astype(str).str.strip().replace({"nan": ""})

    if "Policy Start Date" in df.columns and "Claim Date" in df.columns:
        df["policy_to_claim_days"] = (pd.to_datetime(df["Claim Date"]) - pd.to_datetime(df["Policy Start Date"])).dt.days

    df = df.drop(columns=["Policy Start Date", "Claim Date"], errors="ignore")


    return df