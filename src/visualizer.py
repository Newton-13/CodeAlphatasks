"""
visualizer.py
=============
Reusable, publication-quality visualization functions for the Titanic EDA.

Author: Thiru
Project: Titanic EDA — Data Analytics Internship
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Output directory ─────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Global style ─────────────────────────────────────────────────────────────
PALETTE = {
    "survived": ["#E74C3C", "#2ECC71"],   # Red = No, Green = Yes
    "sex": ["#3498DB", "#E91E8C"],         # Blue = Male, Pink = Female
    "pclass": ["#F39C12", "#2980B9", "#8E44AD"],  # Gold, Blue, Purple
    "main": "#2C3E50",
    "accent": "#E74C3C",
    "positive": "#2ECC71",
    "bg": "#F8F9FA",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CCCCCC",
    "axes.labelcolor": PALETTE["main"],
    "xtick.color": PALETTE["main"],
    "ytick.color": PALETTE["main"],
    "text.color": PALETTE["main"],
    "font.family": "DejaVu Sans",
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def save_fig(filename: str, dpi: int = 150) -> None:
    """Save the current figure to the outputs directory."""
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✅ Saved: {path}")


# ── Individual Plot Functions ─────────────────────────────────────────────────

def plot_missing_heatmap(df: pd.DataFrame) -> None:
    """Visualise missing value positions as a heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Missing Value Analysis", fontsize=16, fontweight="bold", y=1.02)

    # Heatmap of nulls
    sns.heatmap(
        df.isnull(), cbar=False, yticklabels=False,
        cmap=["#2ECC71", "#E74C3C"], ax=axes[0]
    )
    axes[0].set_title("Null Value Map\n(Red = Missing)", fontweight="bold")
    axes[0].set_xlabel("Features")

    # Bar chart of missing %
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    colors = ["#E74C3C" if v > 20 else "#F39C12" if v > 5 else "#F1C40F"
              for v in missing_pct.values]
    axes[1].bar(missing_pct.index, missing_pct.values, color=colors, edgecolor="white")
    axes[1].set_title("Missing Values by Column (%)", fontweight="bold")
    axes[1].set_ylabel("Missing Percentage (%)")
    axes[1].set_xlabel("Columns")
    for i, (col, val) in enumerate(missing_pct.items()):
        axes[1].text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    save_fig("missing_values_analysis.png")


def plot_age_distribution(df: pd.DataFrame) -> None:
    """Plot age distribution overall and by survival status."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Age Distribution Analysis", fontsize=16, fontweight="bold")

    # Overall distribution
    axes[0].hist(df["Age"].dropna(), bins=30, color="#3498DB",
                 edgecolor="white", alpha=0.8)
    axes[0].axvline(df["Age"].median(), color="#E74C3C", linestyle="--",
                    linewidth=2, label=f"Median: {df['Age'].median():.1f}")
    axes[0].axvline(df["Age"].mean(), color="#2ECC71", linestyle="--",
                    linewidth=2, label=f"Mean: {df['Age'].mean():.1f}")
    axes[0].set_title("Overall Age Distribution")
    axes[0].set_xlabel("Age (years)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # By survival
    for survived, label, color in zip([0, 1], ["Did Not Survive", "Survived"],
                                       PALETTE["survived"]):
        subset = df[df["Survived"] == survived]["Age"].dropna()
        axes[1].hist(subset, bins=25, alpha=0.6, label=label, color=color, edgecolor="white")
    axes[1].set_title("Age Distribution by Survival")
    axes[1].set_xlabel("Age (years)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    plt.tight_layout()
    save_fig("age_distribution.png")


def plot_survival_by_category(df: pd.DataFrame, col: str, title: str = None) -> None:
    """Grouped bar chart showing survival rates for a categorical column."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    title = title or f"Survival Analysis by {col}"
    fig.suptitle(title, fontsize=16, fontweight="bold")

    # Count plot
    survival_map = {0: "Did Not Survive", 1: "Survived"}
    plot_df = df.copy()
    plot_df["Survival"] = plot_df["Survived"].map(survival_map)
    sns.countplot(
        data=plot_df, x=col, hue="Survival",
        palette={"Did Not Survive": "#E74C3C", "Survived": "#2ECC71"},
        ax=axes[0], edgecolor="white"
    )
    axes[0].set_title(f"Count by {col} and Survival")
    axes[0].set_xlabel(col)
    axes[0].set_ylabel("Count")
    axes[0].legend(title="Status")

    # Survival rate plot
    survival_rate = (
        df.groupby(col)["Survived"].mean() * 100
    ).reset_index()
    survival_rate.columns = [col, "Survival Rate (%)"]
    bars = axes[1].bar(
        survival_rate[col].astype(str),
        survival_rate["Survival Rate (%)"],
        color="#3498DB", edgecolor="white", alpha=0.85
    )
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, height + 0.5,
                     f"{height:.1f}%", ha="center", fontsize=11, fontweight="bold")
    axes[1].set_title(f"Survival Rate (%) by {col}")
    axes[1].set_xlabel(col)
    axes[1].set_ylabel("Survival Rate (%)")
    axes[1].set_ylim(0, 100)
    axes[1].axhline(df["Survived"].mean() * 100, color="#E74C3C",
                    linestyle="--", linewidth=1.5, label="Overall Avg")
    axes[1].legend()

    plt.tight_layout()
    save_fig(f"survival_by_{col.lower()}.png")


def plot_fare_distribution(df: pd.DataFrame) -> None:
    """Box plot + histogram of Fare, with and without outliers."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Fare Distribution Analysis", fontsize=16, fontweight="bold")

    # Histogram
    axes[0].hist(df["Fare"], bins=40, color="#9B59B6", edgecolor="white", alpha=0.8)
    axes[0].set_title("Fare Distribution (Raw)")
    axes[0].set_xlabel("Fare (£)")
    axes[0].set_ylabel("Count")

    # Box plot with outliers
    axes[1].boxplot(df["Fare"].dropna(), patch_artist=True,
                    boxprops=dict(facecolor="#9B59B6", alpha=0.7),
                    medianprops=dict(color="#E74C3C", linewidth=2))
    axes[1].set_title("Box Plot — Fare (All Data)")
    axes[1].set_ylabel("Fare (£)")

    # Fare by survival
    for survived, label, color in zip([0, 1], ["Did Not Survive", "Survived"],
                                       PALETTE["survived"]):
        subset = df[df["Survived"] == survived]["Fare"]
        axes[2].hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    axes[2].set_title("Fare Distribution by Survival")
    axes[2].set_xlabel("Fare (£)")
    axes[2].set_ylabel("Count")
    axes[2].legend()

    plt.tight_layout()
    save_fig("fare_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Full correlation heatmap for all numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", linewidths=0.5,
        cmap="RdYlGn", center=0, ax=ax,
        annot_kws={"size": 10, "weight": "bold"},
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()
    save_fig("correlation_heatmap.png")


def plot_boxplots_outliers(df: pd.DataFrame) -> None:
    """Box plots for all numeric columns to detect outliers."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in ["PassengerId", "Survived"]]

    n = len(numeric_cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 6))
    fig.suptitle("Outlier Detection — Box Plots", fontsize=16, fontweight="bold")

    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#9B59B6", "#F39C12", "#1ABC9C"]

    for i, (col, ax) in enumerate(zip(numeric_cols, axes)):
        ax.boxplot(
            df[col].dropna(),
            patch_artist=True,
            boxprops=dict(facecolor=colors[i % len(colors)], alpha=0.7),
            medianprops=dict(color="#2C3E50", linewidth=2),
            flierprops=dict(marker="o", markerfacecolor=PALETTE["accent"],
                            markersize=4, alpha=0.5)
        )
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel("Value")

    plt.tight_layout()
    save_fig("boxplots_outliers.png")


def plot_pairplot(df: pd.DataFrame) -> None:
    """Pair plot coloured by survival status."""
    cols = ["Age", "Fare", "SibSp", "Parch", "Survived"]
    plot_df = df[cols].dropna().copy()
    plot_df["Survived"] = plot_df["Survived"].map({0: "No", 1: "Yes"})

    g = sns.pairplot(
        plot_df, hue="Survived",
        palette={"No": "#E74C3C", "Yes": "#2ECC71"},
        plot_kws={"alpha": 0.5, "edgecolor": "none"},
        diag_kind="hist",
        height=2.5
    )
    g.fig.suptitle("Pair Plot — Key Features by Survival", y=1.02,
                   fontsize=15, fontweight="bold")
    g.fig.savefig(os.path.join(OUTPUT_DIR, "pairplot.png"),
                  dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {os.path.join(OUTPUT_DIR, 'pairplot.png')}")


def plot_embarkation_analysis(df: pd.DataFrame) -> None:
    """Pie chart and survival rate by embarkation port."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Embarkation Port Analysis", fontsize=16, fontweight="bold")

    port_map = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
    plot_df = df.copy()
    if plot_df["Embarked"].dtype.name == "category":
        plot_df["Embarked"] = plot_df["Embarked"].astype(str)
    plot_df["Port"] = plot_df["Embarked"].map(port_map).fillna(plot_df["Embarked"])

    # Pie chart
    port_counts = plot_df["Port"].value_counts()
    axes[0].pie(
        port_counts.values, labels=port_counts.index,
        autopct="%1.1f%%", startangle=140,
        colors=["#3498DB", "#F39C12", "#2ECC71"],
        wedgeprops={"edgecolor": "white", "linewidth": 2}
    )
    axes[0].set_title("Passenger Distribution by Port")

    # Survival rate by port
    survival_by_port = plot_df.groupby("Port")["Survived"].mean() * 100
    bars = axes[1].bar(survival_by_port.index, survival_by_port.values,
                       color=["#3498DB", "#F39C12", "#2ECC71"], edgecolor="white")
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, height + 0.5,
                     f"{height:.1f}%", ha="center", fontsize=12, fontweight="bold")
    axes[1].set_title("Survival Rate by Port")
    axes[1].set_ylabel("Survival Rate (%)")
    axes[1].set_ylim(0, 80)

    plt.tight_layout()
    save_fig("embarkation_analysis.png")


def plot_family_survival(df: pd.DataFrame) -> None:
    """Survival rate vs family size."""
    if "FamilySize" not in df.columns:
        df = df.copy()
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    fig, ax = plt.subplots(figsize=(10, 5))
    family_survival = df.groupby("FamilySize")["Survived"].agg(["mean", "count"])
    family_survival["mean"] *= 100

    bars = ax.bar(family_survival.index, family_survival["mean"],
                  color="#3498DB", edgecolor="white", alpha=0.8)
    for bar, (idx, row) in zip(bars, family_survival.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"n={int(row['count'])}", ha="center", fontsize=9, color="#555")

    ax.set_title("Survival Rate by Family Size", fontsize=15, fontweight="bold")
    ax.set_xlabel("Family Size (Self + Relatives)")
    ax.set_ylabel("Survival Rate (%)")
    ax.axhline(df["Survived"].mean() * 100, color="#E74C3C",
               linestyle="--", linewidth=1.5, label="Overall Average")
    ax.set_ylim(0, 100)
    ax.legend()
    plt.tight_layout()
    save_fig("family_size_survival.png")
