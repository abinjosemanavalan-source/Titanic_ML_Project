"""Cross-validation evaluation and model comparison utilities."""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_full_pipeline


def get_candidate_models(random_state: int = 42) -> Dict[str, object]:
    """Return the candidate classifiers with fixed, reproducible hyperparameters."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Evaluate all candidate models using Stratified 5-Fold Cross-Validation."""
    models = get_candidate_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {"accuracy": "accuracy", "roc_auc": "roc_auc"}

    results = []
    for model_name, model in models.items():
        pipeline = build_full_pipeline(model)
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        results.append(
            {
                "Model": model_name,
                "Mean Accuracy": float(scores["test_accuracy"].mean()),
                "Accuracy Std": float(scores["test_accuracy"].std()),
                "Mean ROC-AUC": float(scores["test_roc_auc"].mean()),
            }
        )

    results_df = (
        pd.DataFrame(results)
        .sort_values(by="Mean Accuracy", ascending=False)
        .reset_index(drop=True)
    )
    return results_df, models


def save_comparison_plot(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart comparing model mean CV accuracies."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.bar(results_df["Model"], results_df["Mean Accuracy"])
    plt.title("Titanic Model Comparison - 5 Fold CV")
    plt.ylabel("Mean Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

