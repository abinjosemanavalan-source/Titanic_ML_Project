"""Preprocessing pipeline builders using scikit-learn ColumnTransformer."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.feature_engineering import engineer_features

NUMERIC_FEATURES = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
]

CATEGORICAL_FEATURES = [
    "Sex",
    "Embarked",
    "Title",
    "Deck",
]


def build_feature_transformer() -> FunctionTransformer:
    """Return the feature-engineering transformer."""
    return FunctionTransformer(engineer_features, validate=False)


def build_preprocessor() -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_full_pipeline(classifier) -> Pipeline:
    """Assemble feature engineering, preprocessing, and classifier into one Pipeline."""
    return Pipeline(
        steps=[
            ("features", build_feature_transformer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )

