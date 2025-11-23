"""
training_pipeline.py

Implements run_training() as requested:
- ensures directories
- loads raw data from DATA_RAW (Excel)
- basic feature engineering (lightweight, business-aware)
- builds a sklearn pipeline with TF-IDF + OneHot + passthrough + RandomForest
- trains, evaluates, saves model and predictions
"""



import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from feature_eng_pipeline import basic_feature_engineering

DATA_RAW = 'data/01-raw/pensions_protection_claims.xlsx' # uploaded file

RAW_DIR = 'data/01-raw'
PREPRO_DIR = 'data/02-preprocessed'
MODELS_DIR = 'models'
PRED_DIR = 'data/04-predictions'

RANDOM_STATE = 42

def ensure_dirs():
    for d in [RAW_DIR, PREPRO_DIR, MODELS_DIR, PRED_DIR]:
        os.makedirs(d, exist_ok=True)






def run_training():
    ensure_dirs()

    # 1. Load raw data (we'll read from the provided path)
    # if not os.path.exists(DATA_RAW):
    #     raise FileNotFoundError(f"Raw data not found at {DATA_RAW}")

    df = pd.read_excel("data/01-raw/pensions_protection_claims.xlsx")

    # 2. Basic feature engineering
    df = basic_feature_engineering(df)

    # Save a copy of preprocessed data
    prepro_path = os.path.join(PREPRO_DIR, "claims_clean.csv")
    df.to_csv(prepro_path, index=False)
    print("Saved preprocessed data to", prepro_path)

    # 3. Prepare X and y
    if "Reopened" not in df.columns:
        raise ValueError("Target column Reopened not found")

    # handle optional 'Claim Reopen Reason' column in drop list
    drop_cols = ["Reopened"]
    if "Claim Reopen Reason" in df.columns:
        drop_cols.append("Claim Reopen Reason")

    X = df.drop(columns=drop_cols)
    y = df["Reopened"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # Minimal column selection: numeric + categorical + text
    text_col = "text_all"

    # Identify categorical and numeric columns from X
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    # remove text_col from cat if present
    if text_col in cat_cols:
        cat_cols.remove(text_col)

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # If Claim ID is present, keep it aside for output and drop from features
    id_col = "Claim ID"
    ids = None
    if id_col in X.columns:
        ids = X[id_col]
        X = X.drop(columns=[id_col])

        # update col lists
        if id_col in cat_cols:
            cat_cols.remove(id_col)
        if id_col in num_cols:
            num_cols.remove(id_col)

    # 4. Build preprocessing and model pipeline
    # Text vectorizer
    tfidf = TfidfVectorizer(max_features=300)

    # Column transformer: apply TF-IDF to text_all, OneHot to categorical, passthrough numbers
    transformers = []
    # ensure text_col exists
    if text_col not in X.columns:
        X[text_col] = ""

    transformers.append(("text", tfidf, text_col))
    if cat_cols:
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

        transformers.append(("cat", ohe, cat_cols))

    # remainder='passthrough' will keep numeric columns
    preprocessor = ColumnTransformer(transformers=transformers, remainder="passthrough")

    clf = Pipeline(
        [
            ("preprocess", preprocessor),
            ("scaler", StandardScaler(with_mean=False)),  # with_mean=False because sparse output
            (
                "clf",
                RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE),
            ),
        ]
    )

    # 5. Train-test split
    # if target is all zeros or ones, stratify will fail; handle gracefully
    stratify_y = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify_y
    )

    # 6. Fit
    clf.fit(X_train, y_train)

    # 7. Evaluate
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else np.zeros(len(X_test))
    print(classification_report(y_test, preds))

    # 8. Save model and example predictions
    model_path = os.path.join(MODELS_DIR, "model.pkl")
    joblib.dump(clf, model_path)
    print("Saved model to", model_path)

    # Save predictions for the whole dataset
    all_probs = clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else np.zeros(len(X))
    if ids is not None:
        out_df = pd.DataFrame({id_col: ids})
    else:
        out_df = pd.DataFrame({"index": df.index})

    out_df["predicted_reopened"] = (all_probs >= 0.5).astype(int)
    out_df["prob_reopen"] = all_probs

    pred_path = os.path.join(PRED_DIR, "predictions.xlsx")
    out_df.to_excel(pred_path, index=False)
    print("Saved predictions to", pred_path)


if __name__ == "__main__":
    run_training()