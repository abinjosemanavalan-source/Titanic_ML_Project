"""Feature engineering transformations for the Titanic Survival Prediction pipeline."""

import pandas as pd

COMMON_TITLES = ["Mr", "Miss", "Mrs", "Master"]
TITLE_MAP = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}
DROP_COLUMNS = ["PassengerId", "Name", "Ticket", "Cabin"]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create reproducible domain features without using the target variable.

    Features created:
    - Title: extracted from Name and grouped into Mr, Miss, Mrs, Master, Rare.
    - FamilySize: SibSp + Parch + 1.
    - IsAlone: 1 if FamilySize == 1 else 0.
    - Deck: first character of Cabin, or 'Unknown' when Cabin is missing.
    """
    df = data.copy()

    # Passenger title extracted from Name
    df["Title"] = (
        df["Name"]
        .astype(str)
        .str.extract(r",\s*([^.]*)\.", expand=False)
        .str.strip()
    )
    df["Title"] = df["Title"].replace(TITLE_MAP)
    df["Title"] = df["Title"].where(df["Title"].isin(COMMON_TITLES), "Rare")

    # Family size and solo indicator
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Cabin deck (first character or 'Unknown')
    df["Deck"] = df["Cabin"].where(df["Cabin"].notna(), None)
    df["Deck"] = df["Deck"].astype("object").str[0].fillna("Unknown")

    # Drop raw high-cardinality / identifier columns
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    return df

