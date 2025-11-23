"""
inference_pipeline.py

Loads saved ML pipeline (contains TF-IDF, OneHotEncoder, Scaler, RandomForest)
Runs prediction on new data (Excel or CSV) without Reopened column
Outputs predictions to data/04-predictions/predictions.xlsx
"""

import os
import joblib
import pandas as pd
from feature_eng_pipeline import basic_feature_engineering

MODEL_PATH = "models/model.pkl"
PRED_DIR = "data/04-predictions"

def run_inference(input_path: str):
    # 1. Verify model exists
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train first.")

    model = joblib.load(MODEL_PATH)
    print("Loaded model from", MODEL_PATH)

    # 2. Load input
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input data file not found: {input_path}")

    if input_path.endswith(".xlsx"):
        df = pd.read_excel(input_path)
    else:
        df = pd.read_csv(input_path)

    original_df = df.copy()  # keep original for Claim ID output

    # 3. Apply same feature engineering
    df = basic_feature_engineering(df)

    # 4. Remove target column if present, ensure no leakage
    if "Reopened" in df.columns:
        df = df.drop(columns=["Reopened"])

    # 5. Handle Claim ID for output
    id_col = "Claim ID"
    if id_col in df.columns:
        ids = df[id_col]
        df = df.drop(columns=[id_col], errors="ignore")
    else:
        ids = pd.Series(range(len(df)))  # fallback index

    # 6. Predict using full pipeline (TFIDF + OHE + scaler + model)
    probs = model.predict_proba(df)[:, 1]
    preds = (probs >= 0.5).astype(int)

    # 7. Save output
    os.makedirs(PRED_DIR, exist_ok=True)
    out_df = pd.DataFrame({id_col: ids})
    out_df["predicted_reopened"] = preds
    out_df["prob_reopen"] = probs

    out_path = os.path.join(PRED_DIR, "predictions.xlsx")
    out_df.to_excel(out_path, index=False)

    print("Inference completed. Results saved to:", out_path)


if __name__ == "__main__":
    # Example usage:
    run_inference("data/01-raw/pensions_protection_claims_new.csv")
