import pandas as pd


def validate_dataset(df):

    required_columns = {"label", "text"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain label and text columns"
        )

    if df.empty:
        raise ValueError("Dataset is empty")

    if df["text"].isna().any():
        raise ValueError("Text column contains missing values")

    if df["label"].isna().any():
        raise ValueError("Label column contains missing values")

    valid_labels = {"ham", "spam"}

    actual_labels = set(df["label"].str.lower().unique())

    if not actual_labels.issubset(valid_labels):
        raise ValueError(
            f"Invalid labels found: {actual_labels}"
        )

    return df