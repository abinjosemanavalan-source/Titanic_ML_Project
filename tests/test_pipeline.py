"""Automated tests for the Titanic ML pipeline, submission, and Flask API."""

from pathlib import Path
import sys

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app import create_app
from src.evaluate import evaluate_models
from src.feature_engineering import engineer_features
from src.predict import load_trained_model, predict_passenger


def test_raw_datasets_intact():
    train_df = pd.read_csv(BASE_DIR / "data" / "raw" / "train.csv")
    test_df = pd.read_csv(BASE_DIR / "data" / "raw" / "test.csv")
    assert train_df.shape == (891, 12)
    assert test_df.shape == (418, 11)
    assert "Survived" in train_df.columns
    assert "Survived" not in test_df.columns


def test_feature_engineering_outputs():
    sample = pd.DataFrame(
        [
            {
                "PassengerId": 1,
                "Pclass": 1,
                "Name": "Braund, Mr. Owen Harris",
                "Sex": "male",
                "Age": 22,
                "SibSp": 1,
                "Parch": 0,
                "Ticket": "A/5 21171",
                "Fare": 7.25,
                "Cabin": "C85",
                "Embarked": "S",
            },
            {
                "PassengerId": 2,
                "Pclass": 3,
                "Name": "Heikkinen, Miss. Laina",
                "Sex": "female",
                "Age": 26,
                "SibSp": 0,
                "Parch": 0,
                "Ticket": "3101282",
                "Fare": 7.92,
                "Cabin": None,
                "Embarked": "S",
            },
        ]
    )
    transformed = engineer_features(sample)
    assert list(transformed["Title"]) == ["Mr", "Miss"]
    assert list(transformed["FamilySize"]) == [2, 1]
    assert list(transformed["IsAlone"]) == [0, 1]
    assert list(transformed["Deck"]) == ["C", "Unknown"]
    for dropped in ("PassengerId", "Name", "Ticket", "Cabin"):
        assert dropped not in transformed.columns


def test_cross_validation_and_saved_model():
    train_df = pd.read_csv(BASE_DIR / "data" / "raw" / "train.csv")
    X = train_df.drop(columns=["Survived"])
    y = train_df["Survived"].astype(int)

    results_df, _ = evaluate_models(X, y, n_splits=5, random_state=42)
    assert len(results_df) == 3
    assert results_df.iloc[0]["Model"] == "Random Forest"
    assert results_df.iloc[0]["Mean Accuracy"] > 0.83

    model = load_trained_model(BASE_DIR / "models" / "best_titanic_model.joblib")
    female_pred = predict_passenger(
        model,
        {
            "pclass": 1,
            "sex": "female",
            "age": 29,
            "sibsp": 0,
            "parch": 0,
            "fare": 120.0,
            "embarked": "C",
            "title": "Miss",
            "deck": "B",
        },
    )
    male_pred = predict_passenger(
        model,
        {
            "pclass": 3,
            "sex": "male",
            "age": 26,
            "sibsp": 0,
            "parch": 0,
            "fare": 7.9,
            "embarked": "S",
            "title": "Mr",
            "deck": "Unknown",
        },
    )
    assert female_pred["survived"] in (0, 1)
    assert male_pred["survived"] in (0, 1)
    assert female_pred["survival_probability"] > male_pred["survival_probability"]


def test_submission_file_valid():
    sub_df = pd.read_csv(BASE_DIR / "outputs" / "submissions" / "submission.csv")
    assert len(sub_df) == 418
    assert list(sub_df.columns) == ["PassengerId", "Survived"]
    assert set(sub_df["Survived"].unique()).issubset({0, 1})


def test_flask_api_endpoints():
    app = create_app()
    client = app.test_client()

    assert client.get("/").status_code == 200

    stats_res = client.get("/api/stats")
    assert stats_res.status_code == 200
    stats = stats_res.get_json()
    assert stats["training_records"] == 891
    assert stats["testing_records"] == 418
    assert stats["best_model"] == "Random Forest"

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    assert len(models_res.get_json()["models"]) == 3

    wf_res = client.get("/api/workflow")
    assert wf_res.status_code == 200
    assert len(wf_res.get_json()["stages"]) == 10

    pred_res = client.post(
        "/api/predict",
        json={
            "pclass": 2,
            "sex": "male",
            "age": 5,
            "sibsp": 1,
            "parch": 1,
            "fare": 26.0,
            "embarked": "S",
            "title": "Master",
            "deck": "Unknown",
        },
    )
    assert pred_res.status_code == 200
    pred_json = pred_res.get_json()
    assert pred_json["survived"] in (0, 1)
    assert 0.0 <= pred_json["survival_probability"] <= 1.0

    bad_res = client.post("/api/predict", json={"pclass": 9, "sex": "unknown"})
    assert bad_res.status_code == 400

    sub_res = client.get("/api/submission")
    assert sub_res.status_code == 200
    assert sub_res.get_json()["total_predictions"] == 418

    dl_res = client.get("/api/submission/download")
    assert dl_res.status_code == 200
    assert b"PassengerId,Survived" in dl_res.data

