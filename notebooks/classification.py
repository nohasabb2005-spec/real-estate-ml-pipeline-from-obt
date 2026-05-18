import pandas as pd
import numpy as np
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.preprocessing import (
    clean_data,
    clean_annee,
    split_data,
    encoding_and_scaling,
    apply_oversampling
)


# =====================================================
# CREATE CLASSIFICATION TARGET
# =====================================================

def create_target_classification(df, price_col="prix"):
    """
    Crée une variable classification :
    - 0 = low price
    - 1 = medium price
    - 2 = high price
    """

    df = df.copy()

    df["price_class"] = pd.qcut(
        df[price_col],
        q=3,
        labels=[0, 1, 2]
    )

    return df


# =====================================================
# EVALUATION
# =====================================================

def evaluate_model(name, y_test, preds):

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, average="weighted"), 4),
        "Recall": round(recall_score(y_test, preds, average="weighted"), 4),
        "F1": round(f1_score(y_test, preds, average="weighted"), 4)
    }


# =====================================================
# MAIN PIPELINE
# =====================================================

def train_classification(df, target="price_class"):

    print("\n================ CLEANING ================")

    df = clean_data(df)

    if "annee" in df.columns:
        df = clean_annee(df, "annee")

    print("Cleaning OK")

    # =================================================
    # CREATE TARGET
    # =================================================

    print("\n================ TARGET CREATION ================")

    df = create_target_classification(df, price_col="prix")

    print(df["price_class"].value_counts())

    # =================================================
    # SPLIT
    # =================================================

    print("\n================ SPLIT ================")

    X_train, X_test, y_train, y_test = split_data(
        df,
        prix_col=target
    )

    # =================================================
    # PREPROCESSING
    # =================================================

    print("\n================ PREPROCESSING ================")

    X_train, X_test, preprocessor = encoding_and_scaling(
        X_train,
        X_test
    )

    # =================================================
    # OVERSAMPLING
    # =================================================

    print("\n================ OVERSAMPLING ================")

    X_train, y_train = apply_oversampling(
        X_train,
        y_train
    )

    # =================================================
    # MODELS
    # =================================================

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    best_model = None
    best_score = -1

    # =================================================
    # TRAIN LOOP
    # =================================================

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        metrics = evaluate_model(name, y_test, preds)

        print(metrics)

        results.append(metrics)

        if metrics["F1"] > best_score:
            best_score = metrics["F1"]
            best_model = model
            best_name = name

    # =================================================
    # RESULTS
    # =================================================

    results_df = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.sort_values(by="F1", ascending=False))

    print("\nBEST MODEL:", best_name)
    print("BEST F1:", best_score)

    # =================================================
    # SAVE MODEL
    # =================================================

    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model, "models/best_classification.pkl")

    print("\nModel saved!")

    return best_model, results_df


# =====================================================
# TEST
# =====================================================

if __name__ == "__main__":

    df = pd.read_csv("data/raw/raw_modifies.csv")

    train_classification(df)