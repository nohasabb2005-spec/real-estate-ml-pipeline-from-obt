import os
import joblib
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing import (
    clean_data,
    clean_annee,
    split_data,
    encoding_and_scaling,
    apply_oversampling
)


# =====================================================
# CREATE TARGET
# =====================================================

def create_target_classification(df, price_col="prix"):

    df = df.copy()

    df["price_class"] = pd.qcut(
        df[price_col],
        q=3,
        labels=[0, 1, 2]
    )

    return df


# =====================================================
# TRAIN BEST MODEL ONLY
# =====================================================

def train_classification_model(df):

    print("\n================ CLEANING ================")

    df = clean_data(df)

    if "annee" in df.columns:
        df = clean_annee(df, "annee")

    print("Cleaning OK")

    # ================= TARGET =================

    print("\n================ TARGET CREATION ================")

    df = create_target_classification(df)

    print(df["price_class"].value_counts())

    # ================= SPLIT =================

    print("\n================ SPLIT ================")

    X_train, X_test, y_train, y_test = split_data(
        df,
        prix_col="price_class"
    )

    print("X_train :", X_train.shape)
    print("X_test :", X_test.shape)

    # ================= PREPROCESSING =================

    print("\n================ PREPROCESSING ================")

    X_train, X_test, preprocessor = encoding_and_scaling(
        X_train,
        X_test
    )

    print("Preprocessing OK")

    # ================= OVERSAMPLING =================

    print("\n================ OVERSAMPLING ================")

    X_train, y_train = apply_oversampling(
        X_train,
        y_train
    )

    print("Oversampling OK")

    # ================= BEST MODEL =================

    print("\n================ TRAINING BEST MODEL ================")

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # ================= EVALUATION =================

    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, average="weighted")
    recall = recall_score(y_test, preds, average="weighted")
    f1 = f1_score(y_test, preds, average="weighted")

    print("\n================ MODEL RESULTS ================")
    print(f"Accuracy  : {round(accuracy, 4)}")
    print(f"Precision : {round(precision, 4)}")
    print(f"Recall    : {round(recall, 4)}")
    print(f"F1-score  : {round(f1, 4)}")

    # ================= SAVE =================

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/best_classification_model.pkl")
    joblib.dump(preprocessor, "models/classification_preprocessor.pkl")

    print("\nModel saved successfully!")

    return model, preprocessor, preds


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    df = pd.read_csv("data/raw/raw_modifies.csv")

    print("Dataset loaded:", df.shape)

    train_classification_model(df)