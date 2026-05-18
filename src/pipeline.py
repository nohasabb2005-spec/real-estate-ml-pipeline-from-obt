import pandas as pd

from src.preprocessing import (
    clean_data,
    clean_annee,
    split_data,
    encoding_and_scaling,
    apply_oversampling
)

from src.train_classification import train_classification_model
from src.train_regression import train_regression_model


# =====================================================
# LOAD DATA
# =====================================================

def load_data(path="data/raw/raw_modifies.csv"):
    df = pd.read_csv(path)
    print("Dataset loaded:", df.shape)
    return df


# CLASSIFICATION PIPELINE

def run_classification_pipeline(df):

    print("\n================ CLASSIFICATION PIPELINE ================")

    model, preprocessor, preds = train_classification_model(df)

    print("\nClassification pipeline finished")

    return model


# REGRESSION PIPELINE

def run_regression_pipeline(df):

    print("\n================ REGRESSION PIPELINE ================")

    model, preprocessor, results = train_regression_model(df)

    print("\nRegression pipeline finished")

    return model


# FULL PIPELINE

def run_full_pipeline(data_path="data/raw/raw_modifies.csv"):

    df = load_data(data_path)

    # REGRESSION
    reg_model = run_regression_pipeline(df)

    # CLASSIFICATION
    cls_model = run_classification_pipeline(df)

    print("\n================ PIPELINE COMPLETED ================")

    return reg_model, cls_model