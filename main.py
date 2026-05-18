from src.pipeline import run_full_pipeline


if __name__ == "__main__":

    print("\n================ START ML PIPELINE ================")

    regression_model, classification_model = run_full_pipeline(
        data_path="data/raw/raw_modifies.csv"
    )

    print("\n================ ALL DONE ================")