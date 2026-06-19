"""
data_loader.py
==============
Utility functions for loading and downloading the Titanic dataset.

Author: Thiru
Project: Titanic EDA — Data Analytics Internship
"""

import os
import pandas as pd
import requests
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "titanic_raw.csv")

# Primary source: GitHub (reliable, no auth required)
TITANIC_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)


# ── Functions ────────────────────────────────────────────────────────────────

def ensure_data_dir() -> None:
    """Create the data directory if it doesn't already exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    logger.info(f"Data directory ready: {DATA_DIR}")


def download_titanic_dataset(url: str = TITANIC_URL, save_path: str = RAW_DATA_PATH) -> bool:
    """
    Download the Titanic dataset from a remote URL and save it locally.

    Parameters
    ----------
    url : str
        URL of the CSV file to download.
    save_path : str
        Local path where the file will be saved.

    Returns
    -------
    bool
        True if download was successful, False otherwise.
    """
    try:
        logger.info(f"Downloading Titanic dataset from {url} ...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        with open(save_path, "wb") as file:
            file.write(response.content)

        logger.info(f"Dataset saved successfully to: {save_path}")
        return True

    except requests.exceptions.RequestException as err:
        logger.error(f"Failed to download dataset: {err}")
        return False


def load_titanic_data(data_path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the Titanic dataset from a local CSV file.
    If the file doesn't exist, it is automatically downloaded.

    Parameters
    ----------
    data_path : str
        Path to the local CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded Titanic dataset as a Pandas DataFrame.

    Raises
    ------
    FileNotFoundError
        If the dataset cannot be found or downloaded.
    """
    ensure_data_dir()

    # Download if file doesn't exist
    if not os.path.exists(data_path):
        logger.warning(f"Dataset not found at {data_path}. Attempting download...")
        success = download_titanic_dataset(save_path=data_path)
        if not success:
            # Fallback: use seaborn's built-in dataset
            logger.info("Falling back to Seaborn built-in Titanic dataset...")
            try:
                import seaborn as sns
                df = sns.load_dataset("titanic")
                df.to_csv(data_path, index=False)
                logger.info(f"Seaborn dataset saved to {data_path}")
                return df
            except Exception as e:
                raise FileNotFoundError(
                    f"Could not load dataset from any source. Error: {e}"
                )

    # Load from local file
    df = pd.read_csv(data_path)
    logger.info(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def get_dataset_info(df: pd.DataFrame) -> dict:
    """
    Return a summary dictionary of key dataset properties.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to summarize.

    Returns
    -------
    dict
        Dictionary containing shape, column names, dtypes, and missing value counts.
    """
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "missing_counts": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "duplicate_rows": df.duplicated().sum(),
        "memory_usage_MB": round(df.memory_usage(deep=True).sum() / 1024 ** 2, 4),
    }


if __name__ == "__main__":
    # Quick test
    df = load_titanic_data()
    info = get_dataset_info(df)
    print(f"\nDataset Shape: {info['shape']}")
    print(f"Columns: {info['columns']}")
    print(f"Missing Values:\n{pd.Series(info['missing_counts'])}")
