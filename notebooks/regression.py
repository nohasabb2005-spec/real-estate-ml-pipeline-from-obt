import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline

# Modèles de régression
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from xgboost import XGBRegressor

# Métriques
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Import preprocessing
from src.preprocessing import (
    clean_data,
    clean_annee,
    split_data,
    encoding_and_scaling
)


# =====================================================
# Fonction d'évaluation
# =====================================================

def evaluate_regression_model(model_name, y_test, predictions):

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predictions)

    return {
        "Model": model_name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4)
    }


# =====================================================
# Fonction principale
# =====================================================

def train_multiple_models(df, target_column="prix"):

    print("\n==============================")
    print("CLEANING DATA")
    print("==============================")

    # Nettoyage général
    df = clean_data(df)

    # Nettoyage colonne année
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
    # MODELS
    # =================================================

    models = {

        "LinearRegression": LinearRegression(),

        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ),

        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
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
    best_score = -999999

    # =================================================
    # TRAINING LOOP
    # =================================================

    for model_name, model in models.items():

        print(f"\nTraining {model_name} ...")

        # Entraînement
        model.fit(X_train_processed, y_train)

        # Prédictions
        predictions = model.predict(X_test_processed)

        # Évaluation
        metrics = evaluate_regression_model(
            model_name,
            y_test,
            predictions
        )

        results.append(metrics)

        print(metrics)

        # Sauvegarde meilleur modèle
        if metrics["R2"] > best_score:

            best_score = metrics["R2"]

            best_model = model

            best_model_name = model_name

    # =================================================
    # RESULTS
    # =================================================

    results_df = pd.DataFrame(results)

    print("\n==============================")
    print("MODEL COMPARISON")
    print("==============================")

    print(
        results_df.sort_values(
            by="R2",
            ascending=False
        )
    )

    # SAVE MODEL
   

    joblib.dump(
        best_model,
        "models/regression_model.pkl"
    )

    # Sauvegarde preprocessor
    joblib.dump(
        preprocessor,
        "models/preprocessor.pkl"
    )

    print("\n==============================")
    print("BEST MODEL")
    print("==============================")

    print(f"Best model : {best_model_name}")
    print(f"Best R2 : {best_score}")

    print("\nModel saved successfully.")

    return best_model, results_df


# TEST LOCAL


if __name__ == "__main__":

    # Charger dataset
    df = pd.read_csv("data/raw/raw_modifies.csv")

    print("Dataset loaded :", df.shape)

    # Lancer entraînement
    best_model, results = train_multiple_models(
        df,
        target_column="prix"
    )