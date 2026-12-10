"""Training entrypoint for Titanic Survival Prediction."""

from pathlib import Path
import warnings

import joblib
import pandas as pd

from src.evaluate import evaluate_models, save_comparison_plot
from src.preprocessing import build_full_pipeline

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
GRAPHS_DIR = BASE_DIR / "outputs" / "graphs"
SUBMISSIONS_DIR = BASE_DIR / "outputs" / "submissions"

TRAIN_PATH = RAW_DATA_DIR / "train.csv"
TEST_PATH = RAW_DATA_DIR / "test.csv"


def main() -> None:
    """Run CV comparison, fit the best model on full training data, and export artifacts."""
    for directory in (MODELS_DIR, REPORTS_DIR, GRAPHS_DIR, SUBMISSIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Expected train.csv and test.csv in {RAW_DATA_DIR}"
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X = train_df.drop(columns=["Survived"])
    y = train_df["Survived"].astype(int)

    print("=" * 60)
    print("TITANIC SURVIVAL PREDICTION - MODEL TRAINING")
    print("=" * 60)
    print(f"Training rows: {len(train_df)} | Test rows: {len(test_df)}")

    results_df, models = evaluate_models(X, y, n_splits=5, random_state=42)
    print("\nModel Comparison (Stratified 5-Fold CV):")
    print(results_df.to_string(index=False))

    comparison_path = REPORTS_DIR / "model_comparison.csv"
    results_df.to_csv(comparison_path, index=False)

    graph_path = GRAPHS_DIR / "model_comparison.png"
    save_comparison_plot(results_df, graph_path)

    best_model_name = str(results_df.iloc[0]["Model"])
    best_model = models[best_model_name]
    print(f"\nSelected best model: {best_model_name}")

    final_pipeline = build_full_pipeline(best_model)
    final_pipeline.fit(X, y)

    model_path = MODELS_DIR / "best_titanic_model.joblib"
    joblib.dump(final_pipeline, model_path)

    predictions = final_pipeline.predict(test_df)
    submission = pd.DataFrame(
        {
            "PassengerId": test_df["PassengerId"],
            "Survived": predictions.astype(int),
        }
    )
    submission_path = SUBMISSIONS_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False)

    print(f"Predicted survivors: {int((predictions == 1).sum())}")
    print(f"Predicted non-survivors: {int((predictions == 0).sum())}")
    print(f"Saved model: {model_path}")
    print(f"Saved submission: {submission_path}")
    print(f"Saved comparison: {comparison_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

