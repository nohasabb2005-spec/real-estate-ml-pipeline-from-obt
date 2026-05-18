import os
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.preprocessing import (
    clean_data,
    clean_annee,
    split_data,
    encoding_and_scaling
)


# =====================================================
# TRAIN RANDOM FOREST REGRESSION
# =====================================================

def train_regression_model(df, target_column="prix"):

    print("\n==============================")
    print("CLEANING DATA")
    print("==============================")

    # Nettoyage général
    df = clean_data(df)

    # Nettoyage années
    if "annee" in df.columns:
        df = clean_annee(df, "annee")

    print("Cleaning terminé")

    # =================================================
    # SPLIT
    # =================================================

    print("\n==============================")
    print("TRAIN TEST SPLIT")
    print("==============================")

    X_train, X_test, y_train, y_test = split_data(
        df,
        prix_col=target_column
    )

    print("X_train :", X_train.shape)
    print("X_test :", X_test.shape)

    # =================================================
    # PREPROCESSING
    # =================================================

    print("\n==============================")
    print("ENCODING + SCALING")
    print("==============================")

    X_train_processed, X_test_processed, preprocessor = encoding_and_scaling(
        X_train,
        X_test
    )

    print("Preprocessing terminé")

    # =================================================
    # BEST MODEL : RANDOM FOREST
    # =================================================

    print("\n==============================")
    print("TRAINING RANDOM FOREST")
    print("==============================")

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )

    # Training
    model.fit(X_train_processed, y_train)

    # Predictions
    predictions = model.predict(X_test_processed)

    # =================================================
    # EVALUATION
    # =================================================

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predictions)

    print("\n==============================")
    print("MODEL EVALUATION")
    print("==============================")

    print(f"MAE  : {round(mae, 2)}")
    print(f"RMSE : {round(rmse, 2)}")
    print(f"R2   : {round(r2, 4)}")

   

    # =================================================
    # SAVE MODEL
    # =================================================

    joblib.dump(
        model,
        "models/random_forest_model.pkl"
    )

    # Save preprocessor
    joblib.dump(
        preprocessor,
        "models/preprocessor.pkl"
    )

    print("\n==============================")
    print("MODEL SAVED")
    print("==============================")

    print("RandomForest model saved successfully.")

    return (
        model,
        preprocessor,
        predictions
    )


# =====================================================
# MAIN TEST
# =====================================================

if __name__ == "__main__":

    # Load dataset
    df = pd.read_csv("data/raw/raw_modifies.csv")

    print("Dataset loaded :", df.shape)

    # Train model
    model, preprocessor, predictions = train_regression_model(
        df,
        target_column="prix"
    )