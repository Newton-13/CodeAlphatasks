"""
data_cleaner.py
===============
Data cleaning and preprocessing functions for the Titanic dataset.

Author: Thiru
Project: Titanic EDA — Data Analytics Internship
"""

import os
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CLEANED_DATA_PATH = os.path.join(DATA_DIR, "titanic_cleaned.csv")


# ── Cleaning Functions ───────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute or drop missing values using domain-appropriate strategies.

    Strategy:
        - Age     : Fill with median age (robust to outliers)
        - Embarked: Fill with mode (most frequent port)
        - Cabin   : Drop — too many missing (>77%), not critical for EDA
        - Fare    : Fill with median fare

    Parameters
    ----------
    df : pd.DataFrame
        Raw Titanic DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with missing values handled.
    """
    df = df.copy()

    # Age: fill with median
    median_age = df["Age"].median()
    df["Age"] = df["Age"].fillna(median_age)
    logger.info(f"  Age: filled {df['Age'].isnull().sum()} nulls with median ({median_age:.1f})")

    # Embarked: fill with mode
    if "Embarked" in df.columns:
        mode_embarked = df["Embarked"].mode()[0]
        df["Embarked"] = df["Embarked"].fillna(mode_embarked)
        logger.info(f"  Embarked: filled nulls with mode ('{mode_embarked}')")

    # Cabin: drop — too sparse to be useful
    if "Cabin" in df.columns:
        df = df.drop(columns=["Cabin"])
        logger.info("  Cabin: column dropped (>77% missing)")

    # Fare: fill with median
    if df["Fare"].isnull().any():
        median_fare = df["Fare"].median()
        df["Fare"] = df["Fare"].fillna(median_fare)
        logger.info(f"  Fare: filled nulls with median ({median_fare:.2f})")

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicates removed.
    """
    n_before = len(df)
    df = df.drop_duplicates()
    n_after = len(df)
    removed = n_before - n_after
    if removed > 0:
        logger.info(f"Removed {removed} duplicate row(s).")
    else:
        logger.info("No duplicate rows found.")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features useful for analysis.

    New Features:
        - FamilySize : SibSp + Parch + 1 (self)
        - IsAlone    : 1 if FamilySize == 1, else 0
        - AgeGroup   : Binned age categories
        - FareBin    : Fare quartile labels
        - Title      : Extracted from passenger Name

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with new engineered columns.
    """
    df = df.copy()

    # Family size
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    # Travelling alone flag
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Age group bins
    age_bins = [0, 12, 18, 35, 60, 120]
    age_labels = ["Child", "Teenager", "Young Adult", "Adult", "Senior"]
    df["AgeGroup"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels, right=False)

    # Fare quartile bins
    df["FareBin"] = pd.qcut(df["Fare"], q=4, labels=["Low", "Medium", "High", "Very High"])

    # Extract title from Name
    if "Name" in df.columns:
        df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        # Group rare titles
        common_titles = ["Mr", "Miss", "Mrs", "Master"]
        df["Title"] = df["Title"].apply(
            lambda t: t if t in common_titles else "Other"
        )

    logger.info("Feature engineering complete: FamilySize, IsAlone, AgeGroup, FareBin, Title added.")
    return df


def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cast columns to appropriate data types.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with corrected dtypes.
    """
    df = df.copy()

    # Survived and Pclass as categorical-int
    df["Survived"] = df["Survived"].astype(int)
    df["Pclass"] = df["Pclass"].astype(int)

    # Sex and Embarked as category
    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].astype("category")
    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].astype("category")

    return df


def clean_titanic_data(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """
    Full cleaning pipeline: missing values → duplicates → feature engineering → dtypes.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Titanic dataset.
    save : bool
        If True, saves the cleaned dataset to CSV.

    Returns
    -------
    pd.DataFrame
        Fully cleaned and enriched DataFrame.
    """
    logger.info("Starting data cleaning pipeline...")

    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = engineer_features(df)
    df = fix_data_types(df)

    if save:
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(CLEANED_DATA_PATH, index=False)
        logger.info(f"Cleaned dataset saved to: {CLEANED_DATA_PATH}")

    logger.info(f"Cleaning complete. Final shape: {df.shape}")
    return df


if __name__ == "__main__":
    from data_loader import load_titanic_data
    raw_df = load_titanic_data()
    clean_df = clean_titanic_data(raw_df)
    print(clean_df.info())
    print(clean_df.head())
