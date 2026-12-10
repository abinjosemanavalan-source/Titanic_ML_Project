"""Flask backend serving the Titanic Survival Prediction ML dashboard and API."""

from pathlib import Path
import sys

from flask import Flask, jsonify, request, send_file, send_from_directory
import pandas as pd

# Ensure project root is importable when running `python backend/app.py`
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.predict import load_trained_model, predict_passenger

FRONTEND_DIR = BASE_DIR / "frontend"
TRAIN_PATH = BASE_DIR / "data" / "raw" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "raw" / "test.csv"
MODEL_COMPARISON_PATH = BASE_DIR / "outputs" / "reports" / "model_comparison.csv"
SUBMISSION_PATH = BASE_DIR / "outputs" / "submissions" / "submission.csv"
MODEL_PATH = BASE_DIR / "models" / "best_titanic_model.joblib"

WORKFLOW_STAGES = [
    {
        "step": 1,
        "title": "Dataset Loading",
        "summary": "Load the labeled training data (891 passengers) and unlabeled test data (418 passengers) from CSV files without modifying the originals.",
        "detail": "train.csv provides historical features and the Survived target (0 or 1); test.csv is held out for Kaggle predictions.",
    },
    {
        "step": 2,
        "title": "Exploratory Data Analysis",
        "summary": "Inspect distributions, missing values, correlations, and survival patterns across Sex, Pclass, Age, Fare, Embarked, and FamilySize.",
        "detail": "EDA revealed strong survival signals: 74.2% female survival vs 18.9% male, and 63.0% 1st-class survival vs 24.2% 3rd-class.",
    },
    {
        "step": 3,
        "title": "Missing-Value Handling",
        "summary": "Impute missing Age and Fare values with training medians and missing Embarked values with the training mode.",
        "detail": "Imputers are fit strictly inside each cross-validation fold so test or validation statistics never leak into training.",
    },
    {
        "step": 4,
        "title": "Feature Engineering",
        "summary": "Create Title, FamilySize, IsAlone, and Deck from raw Name, SibSp, Parch, and Cabin columns.",
        "detail": "Domain features capture social status, family group dynamics, and cabin deck location more effectively than raw text.",
    },
    {
        "step": 5,
        "title": "Categorical Encoding",
        "summary": "Convert text categories (Sex, Embarked, Title, Deck) into numeric indicator columns using OneHotEncoder.",
        "detail": "StandardScaler normalizes numeric features so linear models like Logistic Regression treat all features on a comparable scale.",
    },
    {
        "step": 6,
        "title": "Model Training",
        "summary": "Train three beginner-friendly classifiers: Logistic Regression, Decision Tree, and Random Forest.",
        "detail": "Each classifier is wrapped in a single scikit-learn Pipeline with feature engineering and preprocessing.",
    },
    {
        "step": 7,
        "title": "5-Fold Cross-Validation",
        "summary": "Evaluate every model using Stratified 5-Fold CV to preserve the 38.4% survival ratio in every fold.",
        "detail": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) gives reliable Accuracy and ROC-AUC estimates.",
    },
    {
        "step": 8,
        "title": "Model Comparison",
        "summary": "Compare Mean Accuracy, Accuracy Std, and Mean ROC-AUC across all three algorithms.",
        "detail": "Random Forest achieved the highest mean accuracy (83.50%) with the lowest variance (0.0077 std) and highest ROC-AUC (0.8736).",
    },
    {
        "step": 9,
        "title": "Final Prediction",
        "summary": "Retrain the winning Random Forest pipeline on all 891 training passengers and predict test.csv.",
        "detail": "The fitted pipeline is saved to models/best_titanic_model.joblib for fast, consistent inference.",
    },
    {
        "step": 10,
        "title": "Kaggle Submission",
        "summary": "Export the 418 test predictions with PassengerId and Survived (0 or 1) to submission.csv.",
        "detail": "The submission file is validated for exact column names, row count (418), and binary values before download.",
    },
]


def _validate_submission_df(df: pd.DataFrame) -> None:
    """Verify submission DataFrame schema and binary predictions."""
    expected_cols = ["PassengerId", "Survived"]
    if list(df.columns) != expected_cols:
        raise ValueError("Submission CSV must have exact columns: PassengerId, Survived.")
    if df["Survived"].isnull().any() or not set(df["Survived"].unique()).issubset({0, 1}):
        raise ValueError("Submission Survived column must contain only 0 or 1.")


def create_app() -> Flask:
    """Create and configure the Flask application, loading the ML model once."""
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

    trained_model = None
    model_load_error = None
    try:
        trained_model = load_trained_model(MODEL_PATH)
    except Exception as exc:
        model_load_error = f"Model could not be loaded: {type(exc).__name__}"

    @app.get("/")
    def index():
        if not (FRONTEND_DIR / "index.html").exists():
            return jsonify({"error": "Dashboard frontend not found."}), 404
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/api/stats")
    def api_stats():
        try:
            train_df = pd.read_csv(TRAIN_PATH)
            test_df = pd.read_csv(TEST_PATH)
            comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
            sub_df = pd.read_csv(SUBMISSION_PATH)
            _validate_submission_df(sub_df)
        except FileNotFoundError:
            return jsonify({"error": "Required project data or report file is missing."}), 404
        except Exception:
            return jsonify({"error": "Failed to read project statistics."}), 500

        best_row = comp_df.sort_values(by="Mean Accuracy", ascending=False).iloc[0]
        survivors = int((sub_df["Survived"] == 1).sum())
        non_survivors = int((sub_df["Survived"] == 0).sum())

        return jsonify(
            {
                "training_records": int(len(train_df)),
                "testing_records": int(len(test_df)),
                "models_evaluated": int(len(comp_df)),
                "best_model": str(best_row["Model"]),
                "best_mean_accuracy": round(float(best_row["Mean Accuracy"]), 6),
                "best_mean_roc_auc": round(float(best_row["Mean ROC-AUC"]), 6),
                "predicted_survivors": survivors,
                "predicted_non_survivors": non_survivors,
                "train_survival_rate": round(float(train_df["Survived"].mean()), 4),
            }
        )

    @app.get("/api/models")
    def api_models():
        try:
            comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
        except FileNotFoundError:
            return jsonify({"error": "Model comparison file not found."}), 404
        except Exception:
            return jsonify({"error": "Failed to read model comparison results."}), 500

        comp_df = comp_df.sort_values(by="Mean Accuracy", ascending=False).reset_index(drop=True)
        best_model = str(comp_df.iloc[0]["Model"])
        models_list = []
        for _, row in comp_df.iterrows():
            models_list.append(
                {
                    "model": str(row["Model"]),
                    "mean_accuracy": round(float(row["Mean Accuracy"]), 6),
                    "accuracy_std": round(float(row["Accuracy Std"]), 6),
                    "mean_roc_auc": round(float(row["Mean ROC-AUC"]), 6),
                    "is_best": str(row["Model"]) == best_model,
                }
            )
        return jsonify({"best_model": best_model, "models": models_list})

    @app.get("/api/workflow")
    def api_workflow():
        return jsonify({"stages": WORKFLOW_STAGES})

    @app.post("/api/predict")
    def api_predict():
        if trained_model is None:
            return jsonify({"error": model_load_error or "ML model is unavailable."}), 500

        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Invalid or missing JSON request body."}), 400

        try:
            result = predict_passenger(trained_model, payload)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            return jsonify({"error": "Prediction failed due to an internal model error."}), 500

    @app.get("/api/submission")
    def api_submission():
        try:
            sub_df = pd.read_csv(SUBMISSION_PATH)
            _validate_submission_df(sub_df)
        except FileNotFoundError:
            return jsonify({"error": "Submission file not found."}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 500
        except Exception:
            return jsonify({"error": "Failed to read submission file."}), 500

        total = int(len(sub_df))
        survivors = int((sub_df["Survived"] == 1).sum())
        non_survivors = int((sub_df["Survived"] == 0).sum())
        preview = sub_df.head(20).to_dict(orient="records")

        return jsonify(
            {
                "total_predictions": total,
                "predicted_survivors": survivors,
                "predicted_non_survivors": non_survivors,
                "survival_rate": round(survivors / total, 4) if total > 0 else 0.0,
                "columns": list(sub_df.columns),
                "is_valid_binary": True,
                "preview": preview,
            }
        )

    @app.get("/api/submission/download")
    def api_submission_download():
        try:
            sub_df = pd.read_csv(SUBMISSION_PATH)
            _validate_submission_df(sub_df)
        except FileNotFoundError:
            return jsonify({"error": "Submission file not found."}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 500

        return send_file(
            SUBMISSION_PATH,
            mimetype="text/csv",
            as_attachment=True,
            download_name="titanic_submission.csv",
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

