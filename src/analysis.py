"""
analysis.py
===========
Core analytical functions that answer business questions from the Titanic dataset.

Author: Thiru
Project: Titanic EDA — Data Analytics Internship
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


def overall_survival_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Q1: What was the overall survival rate?

    Returns
    -------
    dict with total, survived, not_survived, survival_rate
    """
    total = len(df)
    survived = df["Survived"].sum()
    not_survived = total - survived
    rate = survived / total * 100

    return {
        "total_passengers": total,
        "survived": int(survived),
        "not_survived": int(not_survived),
        "survival_rate_pct": round(rate, 2),
        "mortality_rate_pct": round(100 - rate, 2),
    }


def survival_by_gender(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q2: How did gender affect survival probability?

    Returns a DataFrame with survival rate and counts by gender.
    """
    result = df.groupby("Sex").agg(
        Total=("Survived", "count"),
        Survived=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
    ).reset_index()
    return result


def survival_by_pclass(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q3: Which passenger class had the best survival rate?
    """
    result = df.groupby("Pclass").agg(
        Total=("Survived", "count"),
        Survived=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
    ).reset_index()
    result["Pclass_Label"] = result["Pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"})
    return result


def survival_by_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q4: Did children have a higher survival rate than adults?
    """
    if "AgeGroup" not in df.columns:
        bins = [0, 12, 18, 35, 60, 120]
        labels = ["Child", "Teenager", "Young Adult", "Adult", "Senior"]
        df = df.copy()
        df["AgeGroup"] = pd.cut(df["Age"], bins=bins, labels=labels, right=False)

    result = df.groupby("AgeGroup", observed=True).agg(
        Total=("Survived", "count"),
        Survived=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
    ).reset_index()
    return result


def fare_survival_correlation(df: pd.DataFrame) -> Dict[str, float]:
    """
    Q5: Is there a correlation between fare paid and survival?
    """
    corr = df["Fare"].corr(df["Survived"])
    avg_fare_survived = df[df["Survived"] == 1]["Fare"].mean()
    avg_fare_not = df[df["Survived"] == 0]["Fare"].mean()

    return {
        "fare_survival_correlation": round(corr, 4),
        "avg_fare_survived": round(avg_fare_survived, 2),
        "avg_fare_not_survived": round(avg_fare_not, 2),
        "fare_difference": round(avg_fare_survived - avg_fare_not, 2),
    }


def family_size_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q6: Did family size affect survival chances?
    """
    if "FamilySize" not in df.columns:
        df = df.copy()
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    result = df.groupby("FamilySize").agg(
        Total=("Survived", "count"),
        Survived=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
    ).reset_index()
    return result


def gender_class_survival_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q7: How did the combination of gender and class affect survival?
    Returns a pivot table: rows=Sex, columns=Pclass, values=Survival Rate.
    """
    pivot = df.pivot_table(
        values="Survived", index="Sex", columns="Pclass",
        aggfunc="mean"
    ) * 100
    pivot.columns = [f"Class {c} Survival %" for c in pivot.columns]
    pivot = pivot.round(2)
    return pivot


def embarkation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q8: Did embarkation port influence survival?
    """
    port_map = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
    plot_df = df.copy()
    if plot_df["Embarked"].dtype.name == "category":
        plot_df["Embarked"] = plot_df["Embarked"].astype(str)
    plot_df["Port"] = plot_df["Embarked"].map(port_map).fillna(plot_df["Embarked"])

    result = plot_df.groupby("Port").agg(
        Total=("Survived", "count"),
        Survived=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
        Avg_Fare=("Fare", lambda x: round(x.mean(), 2)),
    ).reset_index()
    return result


def alone_vs_family_survival(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q9: Did travelling alone vs with family affect survival?
    """
    if "IsAlone" not in df.columns:
        df = df.copy()
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    result = df.groupby("IsAlone").agg(
        Total=("Survived", "count"),
        Survived=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
    ).reset_index()
    result["IsAlone"] = result["IsAlone"].map({0: "With Family", 1: "Alone"})
    return result


def title_survival_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q10: How did passenger title (social status) relate to survival?
    """
    if "Title" not in df.columns:
        df = df.copy()
        df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        common_titles = ["Mr", "Miss", "Mrs", "Master"]
        df["Title"] = df["Title"].apply(lambda t: t if t in common_titles else "Other")

    result = df.groupby("Title").agg(
        Total=("Survived", "count"),
        Survived=("Survived", "sum"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
        Avg_Age=("Age", lambda x: round(x.mean(), 1)),
    ).reset_index().sort_values("Survival_Rate", ascending=False)
    return result


def age_fare_by_class(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q11: How did average age and fare differ across passenger classes?
    """
    result = df.groupby("Pclass").agg(
        Avg_Age=("Age", lambda x: round(x.mean(), 1)),
        Median_Age=("Age", "median"),
        Avg_Fare=("Fare", lambda x: round(x.mean(), 2)),
        Median_Fare=("Fare", "median"),
    ).reset_index()
    result["Pclass"] = result["Pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"})
    return result


def sibling_spouse_survival(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q12: Did having siblings or spouses aboard affect survival?
    """
    result = df.groupby("SibSp").agg(
        Total=("Survived", "count"),
        Survival_Rate=("Survived", lambda x: round(x.mean() * 100, 2)),
    ).reset_index()
    return result


def generate_summary_report(df: pd.DataFrame) -> str:
    """
    Generate a formatted text summary of all key findings.

    Returns
    -------
    str : Formatted summary string
    """
    stats = overall_survival_stats(df)
    gender = survival_by_gender(df)
    pclass = survival_by_pclass(df)

    lines = [
        "=" * 60,
        "      TITANIC EDA — KEY FINDINGS SUMMARY REPORT",
        "=" * 60,
        "",
        "1. OVERALL SURVIVAL",
        f"   • Total Passengers : {stats['total_passengers']}",
        f"   • Survived         : {stats['survived']} ({stats['survival_rate_pct']}%)",
        f"   • Did Not Survive  : {stats['not_survived']} ({stats['mortality_rate_pct']}%)",
        "",
        "2. SURVIVAL BY GENDER",
    ]
    for _, row in gender.iterrows():
        lines.append(f"   • {row['Sex'].capitalize():<8}: {row['Survival_Rate']}% survival rate")

    lines += [
        "",
        "3. SURVIVAL BY CLASS",
    ]
    for _, row in pclass.iterrows():
        lines.append(f"   • {row['Pclass_Label']}: {row['Survival_Rate']}% survival rate")

    fare_info = fare_survival_correlation(df)
    lines += [
        "",
        "4. FARE & SURVIVAL",
        f"   • Fare-Survival Correlation : {fare_info['fare_survival_correlation']}",
        f"   • Avg Fare (Survived)       : £{fare_info['avg_fare_survived']}",
        f"   • Avg Fare (Not Survived)   : £{fare_info['avg_fare_not_survived']}",
        "",
        "=" * 60,
        "  Conclusion: Class, gender, and fare were the strongest",
        "  predictors of survival on the Titanic.",
        "=" * 60,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_titanic_data
    from data_cleaner import clean_titanic_data

    raw_df = load_titanic_data()
    df = clean_titanic_data(raw_df, save=False)

    print(generate_summary_report(df))
    print("\nGender Analysis:")
    print(survival_by_gender(df).to_string(index=False))
    print("\nClass Analysis:")
    print(survival_by_pclass(df).to_string(index=False))
