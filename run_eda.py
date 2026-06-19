"""
run_eda.py
==========
Standalone script to run the full Titanic EDA pipeline.
Generates all plots to the outputs/ folder without needing Jupyter.

Usage:
    python run_eda.py

Author: Thiru
Project: Titanic EDA — Data Analytics Internship
"""

import os
import sys
import warnings

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add src to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(project_root, "src"))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from data_loader import load_titanic_data
from data_cleaner import clean_titanic_data
import analysis as ana
import visualizer as viz

warnings.filterwarnings("ignore")

# ── Settings ──────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "axes.titleweight": "bold",
})

OUTPUT_DIR = os.path.join(project_root, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE_SURVIVED = ["#E74C3C", "#2ECC71"]


def save(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {name}")


def main():
    print("\n" + "=" * 60)
    print("  [TITANIC EDA] STANDALONE PIPELINE")
    print("=" * 60)

    # Step 1: Load Data
    print("\n[1/7] Loading dataset...")
    raw_df = load_titanic_data()
    print(f"  Shape: {raw_df.shape}")

    # Step 2: Clean Data
    print("\n[2/7] Cleaning and engineering features...")
    df = clean_titanic_data(raw_df, save=True)
    print(f"  Clean shape: {df.shape}")

    # Step 3: Missing Values Plot
    print("\n[3/7] Generating missing value analysis plot...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Missing Value Analysis", fontsize=16, fontweight="bold")
    sns.heatmap(raw_df.isnull(), cbar=False, yticklabels=False,
                cmap=["#2ECC71", "#E74C3C"], ax=axes[0])
    axes[0].set_title("Null Value Map (Red = Missing)", fontweight="bold")
    missing_pct = (raw_df.isnull().sum() / len(raw_df) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    colors_bar = ["#E74C3C" if v > 20 else "#F39C12" if v > 5 else "#F1C40F"
                  for v in missing_pct.values]
    axes[1].bar(missing_pct.index, missing_pct.values, color=colors_bar, edgecolor="white")
    for i, (col, val) in enumerate(missing_pct.items()):
        axes[1].text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")
    axes[1].set_title("Missing Values by Column (%)", fontweight="bold")
    axes[1].set_ylabel("Missing %")
    plt.tight_layout()
    save("missing_values_analysis.png")

    # Step 4: Univariate Plots
    print("\n[4/7] Generating univariate analysis plots...")

    # Overall survival pie
    stats = ana.overall_survival_stats(df)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie([stats["survived"], stats["not_survived"]],
           labels=["Survived", "Did Not Survive"],
           autopct="%1.1f%%", colors=["#2ECC71", "#E74C3C"],
           startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 3},
           textprops={"fontsize": 13})
    ax.set_title("Overall Titanic Survival Rate", fontsize=16, fontweight="bold", pad=20)
    plt.tight_layout()
    save("overall_survival_pie.png")


    # Age distribution
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Age Distribution Analysis", fontsize=16, fontweight="bold")
    axes[0].hist(df["Age"].dropna(), bins=35, color="#3498DB", edgecolor="white", alpha=0.8)
    axes[0].axvline(df["Age"].median(), color="#E74C3C", linestyle="--", linewidth=2,
                    label=f"Median: {df['Age'].median():.1f}")
    axes[0].axvline(df["Age"].mean(), color="#2ECC71", linestyle="--", linewidth=2,
                    label=f"Mean: {df['Age'].mean():.1f}")
    axes[0].set_title("Age Histogram")
    axes[0].set_xlabel("Age (years)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    sns.kdeplot(df["Age"].dropna(), ax=axes[1], fill=True, color="#3498DB", alpha=0.6)
    axes[1].set_title("Age Density Plot (KDE)")
    axes[1].set_xlabel("Age (years)")
    axes[1].set_ylabel("Density")
    plt.tight_layout()
    save("age_distribution.png")

    # Fare distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Fare Distribution Analysis", fontsize=16, fontweight="bold")
    axes[0].hist(df["Fare"], bins=40, color="#9B59B6", edgecolor="white", alpha=0.8)
    axes[0].set_title("Fare Distribution (Raw)")
    axes[0].set_xlabel("Fare (£)")
    axes[0].set_ylabel("Count")
    log_fare = np.log1p(df["Fare"])
    axes[1].hist(log_fare, bins=40, color="#E67E22", edgecolor="white", alpha=0.8)
    axes[1].set_title("Log(Fare) Distribution")
    axes[1].set_xlabel("log(1 + Fare)")
    axes[1].set_ylabel("Count")
    axes[2].boxplot(df["Fare"].dropna(), patch_artist=True,
                    boxprops=dict(facecolor="#9B59B6", alpha=0.7),
                    medianprops=dict(color="#E74C3C", linewidth=2))
    axes[2].set_title("Box Plot — Fare")
    axes[2].set_ylabel("Fare (£)")
    plt.tight_layout()
    save("fare_distribution.png")

    # Categorical distributions
    cat_cols_plot = ["Survived", "Pclass", "Sex", "Embarked"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Categorical Feature Distributions", fontsize=16, fontweight="bold")
    colors_list = [["#E74C3C", "#2ECC71"], ["#F39C12", "#3498DB", "#8E44AD"],
                   ["#3498DB", "#E91E8C"], ["#27AE60", "#F39C12", "#E74C3C"]]
    for ax, col, colors in zip(axes, cat_cols_plot, colors_list):
        vc = df[col].astype(str).value_counts().sort_index()
        bars = ax.bar(vc.index, vc.values, color=colors[:len(vc)], edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2,
                    f"{h}", ha="center", fontsize=11, fontweight="bold")
        ax.set_title(f"{col} Distribution", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    plt.tight_layout()
    save("categorical_distributions.png")

    # Age group distribution
    if "AgeGroup" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        age_counts = df["AgeGroup"].value_counts().sort_index()
        colors = ["#E74C3C", "#F39C12", "#3498DB", "#2ECC71", "#9B59B6"]
        bars = ax.bar(age_counts.index.astype(str), age_counts.values,
                      color=colors[:len(age_counts)], edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2,
                    f"{h}\n({h/len(df)*100:.1f}%)", ha="center", fontsize=10)
        ax.set_title("Passenger Distribution by Age Group", fontsize=14, fontweight="bold")
        ax.set_xlabel("Age Group")
        ax.set_ylabel("Count")
        plt.tight_layout()
        save("age_group_distribution.png")

    # Step 5: Bivariate Plots
    print("\n[5/7] Generating bivariate analysis plots...")

    # Survival by gender
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Survival Analysis by Gender", fontsize=16, fontweight="bold")
    sns.countplot(data=df, x="Sex", hue="Survived",
                  palette={0: "#E74C3C", 1: "#2ECC71"},
                  ax=axes[0], edgecolor="white")
    axes[0].set_title("Survival Count by Gender")
    axes[0].legend(["Did Not Survive", "Survived"])
    sbg = df.groupby("Sex")["Survived"].mean() * 100
    bars = axes[1].bar(sbg.index, sbg.values,
                       color=["#3498DB", "#E91E8C"], edgecolor="white", alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1,
                     f"{h:.1f}%", ha="center", fontsize=13, fontweight="bold")
    axes[1].set_title("Survival Rate (%) by Gender")
    axes[1].set_ylabel("Survival Rate (%)")
    axes[1].set_ylim(0, 90)
    axes[1].axhline(df["Survived"].mean() * 100, color="gray", linestyle="--", label="Overall Avg")
    axes[1].legend()
    plt.tight_layout()
    save("survival_by_sex.png")

    # Survival by class
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Survival Analysis by Passenger Class", fontsize=16, fontweight="bold")
    sns.countplot(data=df, x="Pclass", hue="Survived",
                  palette={0: "#E74C3C", 1: "#2ECC71"},
                  ax=axes[0], edgecolor="white")
    axes[0].set_title("Survival Count by Class")
    axes[0].set_xlabel("Passenger Class")
    axes[0].set_xticklabels(["1st Class", "2nd Class", "3rd Class"])
    axes[0].legend(["Did Not Survive", "Survived"])
    sbc = df.groupby("Pclass")["Survived"].mean() * 100
    bars = axes[1].bar(["1st Class", "2nd Class", "3rd Class"], sbc.values,
                       color=["#F39C12", "#3498DB", "#8E44AD"], edgecolor="white", alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1,
                     f"{h:.1f}%", ha="center", fontsize=13, fontweight="bold")
    axes[1].set_title("Survival Rate (%) by Class")
    axes[1].set_ylabel("Survival Rate (%)")
    axes[1].set_ylim(0, 80)
    plt.tight_layout()
    save("survival_by_pclass.png")

    # Age vs survival
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Age vs Survival Analysis", fontsize=16, fontweight="bold")
    for survived, label, color in zip([0, 1], ["Did Not Survive", "Survived"],
                                       PALETTE_SURVIVED):
        subset = df[df["Survived"] == survived]["Age"]
        axes[0].hist(subset, bins=25, alpha=0.6, label=label, color=color, edgecolor="white")
    axes[0].set_title("Age Distribution by Survival")
    axes[0].set_xlabel("Age (years)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    df_plot = df.copy()
    df_plot["Survived_Label"] = df_plot["Survived"].map({0: "Did Not Survive", 1: "Survived"})
    sns.violinplot(data=df_plot, x="Survived_Label", y="Age",
                   palette={"Did Not Survive": "#E74C3C", "Survived": "#2ECC71"},
                   ax=axes[1], inner="box")
    axes[1].set_title("Age Distribution Violin Plot by Survival")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Age (years)")
    plt.tight_layout()
    save("age_vs_survival.png")

    # Fare vs survival
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Fare vs Survival Analysis", fontsize=16, fontweight="bold")
    for survived, label, color in zip([0, 1], ["Did Not Survive", "Survived"],
                                       PALETTE_SURVIVED):
        subset = df[df["Survived"] == survived]["Fare"]
        axes[0].hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    axes[0].set_title("Fare Distribution by Survival")
    axes[0].set_xlabel("Fare (£)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    colors_scatter = df["Survived"].map({0: "#E74C3C", 1: "#2ECC71"})
    axes[1].scatter(df["Age"], df["Fare"], c=colors_scatter, alpha=0.5, s=30)
    survived_patch = mpatches.Patch(color="#2ECC71", label="Survived")
    not_survived_patch = mpatches.Patch(color="#E74C3C", label="Did Not Survive")
    axes[1].legend(handles=[survived_patch, not_survived_patch])
    axes[1].set_title("Age vs Fare (Coloured by Survival)")
    axes[1].set_xlabel("Age (years)")
    axes[1].set_ylabel("Fare (£)")
    plt.tight_layout()
    save("fare_vs_survival.png")

    # Embarkation analysis
    viz.plot_embarkation_analysis(df)

    # Step 6: Multivariate Plots
    print("\n[6/7] Generating multivariate analysis plots...")

    # Correlation heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", linewidths=0.5,
                cmap="RdYlGn", center=0, ax=ax,
                annot_kws={"size": 10, "weight": "bold"},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()
    save("correlation_heatmap.png")

    # Gender × Class heatmap
    fig, ax = plt.subplots(figsize=(8, 4))
    pivot_raw = df.pivot_table(values="Survived", index="Sex",
                                columns="Pclass", aggfunc="mean") * 100
    pivot_raw.columns = ["1st Class", "2nd Class", "3rd Class"]
    sns.heatmap(pivot_raw, annot=True, fmt=".1f", cmap="RdYlGn",
                linewidths=0.5, ax=ax, vmin=0, vmax=100,
                annot_kws={"size": 14, "weight": "bold"},
                cbar_kws={"label": "Survival Rate (%)"})
    ax.set_title("Survival Rate (%) by Gender × Passenger Class",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Gender")
    plt.tight_layout()
    save("gender_class_heatmap.png")

    # Outlier box plots
    viz.plot_boxplots_outliers(df)

    # Family size survival
    viz.plot_family_survival(df)

    # Pair plot
    cols = ["Age", "Fare", "SibSp", "Parch", "Survived"]
    pp_df = df[cols].dropna().copy()
    pp_df["Survived"] = pp_df["Survived"].map({0: "No", 1: "Yes"})
    g = sns.pairplot(pp_df, hue="Survived",
                     palette={"No": "#E74C3C", "Yes": "#2ECC71"},
                     plot_kws={"alpha": 0.4, "edgecolor": "none"},
                     diag_kind="hist", height=2.5)
    g.fig.suptitle("Pair Plot — Key Features Coloured by Survival", y=1.02,
                   fontsize=14, fontweight="bold")
    pp_path = os.path.join(OUTPUT_DIR, "pairplot.png")
    g.fig.savefig(pp_path, dpi=100, bbox_inches="tight")
    plt.close("all")
    print("  [OK] pairplot.png")

    # Title survival
    title_df = ana.title_survival_analysis(df)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(title_df["Title"], title_df["Survival_Rate"],
                  color=["#2ECC71", "#E91E8C", "#3498DB", "#F39C12", "#E74C3C"],
                  edgecolor="white", alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1,
                f"{h:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_title("Survival Rate by Passenger Title (Social Status)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Title")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 100)
    ax.axhline(df["Survived"].mean() * 100, color="gray", linestyle="--", label="Overall Average")
    ax.legend()
    plt.tight_layout()
    save("title_survival.png")

    # Step 7: Summary Report
    print("\n[7/7] Generating summary report...")
    report = ana.generate_summary_report(df)
    print(report)

    # List outputs
    saved_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".png")])
    print(f"\n[FILES] {len(saved_files)} plot files saved to: {OUTPUT_DIR}")
    for i, f in enumerate(saved_files, 1):
        size_kb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) // 1024
        print(f"   {i:>2}. {f:<40} ({size_kb:>4} KB)")

    print("\n" + "=" * 60)
    print("  [DONE] EDA PIPELINE COMPLETE!")
    print("  All outputs saved to the outputs/ directory.")
    print("=" * 60)


if __name__ == "__main__":
    main()
