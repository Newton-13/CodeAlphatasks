# 🚢 Titanic Dataset — Exploratory Data Analysis (EDA)
### Data Analytics Internship Project

<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/RMS_Titanic_3.jpg/1200px-RMS_Titanic_3.jpg" alt="Titanic" width="600"/>
</p>

---

## 📌 Project Overview

This project presents a **complete Exploratory Data Analysis (EDA)** of the Titanic passenger dataset. The goal is to uncover patterns, trends, and relationships within the data that can help explain **survival outcomes** during the Titanic disaster of 1912.

This project was built as part of a **Data Analytics Internship** submission, demonstrating proficiency in:
- Data Cleaning & Preprocessing
- Statistical Analysis
- Data Visualization
- Insight Generation & Business Storytelling

---

## 🎯 Objectives

1. Understand the structure and quality of the Titanic dataset
2. Handle missing values and data inconsistencies
3. Perform univariate, bivariate, and multivariate analysis
4. Identify key factors influencing passenger survival
5. Answer 10+ meaningful analytical questions
6. Summarize findings in a clear, concise manner

---

## 📁 Project Structure

```
CAP/
│
├── 📂 data/                          # Raw and processed datasets
│   ├── titanic_raw.csv               # Original dataset (auto-downloaded)
│   └── titanic_cleaned.csv           # Cleaned dataset after preprocessing
│
├── 📂 notebooks/                     # Jupyter Notebooks
│   └── titanic_eda.ipynb             # Main EDA notebook (step-by-step)
│
├── 📂 src/                           # Python source scripts
│   ├── data_loader.py                # Dataset loading & download utilities
│   ├── data_cleaner.py               # Data cleaning functions
│   ├── visualizer.py                 # Reusable visualization functions
│   └── analysis.py                   # Core analytical functions
│
├── 📂 outputs/                       # Generated plots and figures
│   ├── missing_values_heatmap.png
│   ├── age_distribution.png
│   ├── survival_by_class.png
│   ├── correlation_heatmap.png
│   └── ... (all generated plots)
│
├── 📂 presentation/                  # Project presentation materials
│   ├── slides_outline.md             # Slide-by-slide presentation outline
│   └── video_script.md               # 2–3 minute video explanation script
│
├── 📄 README.md                      # Project documentation (this file)
└── 📄 requirements.txt               # Python dependencies
```

---

## 📊 Dataset Description

| Property        | Details                                      |
|-----------------|----------------------------------------------|
| **Source**      | [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic) / Seaborn built-in |
| **Records**     | 891 passenger records                        |
| **Features**    | 12 columns                                   |
| **Target**      | `Survived` (0 = No, 1 = Yes)                |

### Feature Dictionary

| Column       | Type        | Description                                           |
|--------------|-------------|-------------------------------------------------------|
| PassengerId  | Integer     | Unique identifier for each passenger                 |
| Survived     | Integer     | Survival status (0 = No, 1 = Yes)                    |
| Pclass       | Integer     | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)            |
| Name         | String      | Full name of the passenger                           |
| Sex          | Categorical | Gender (male/female)                                 |
| Age          | Float       | Age in years                                         |
| SibSp        | Integer     | Number of siblings/spouses aboard                    |
| Parch        | Integer     | Number of parents/children aboard                    |
| Ticket       | String      | Ticket number                                        |
| Fare         | Float       | Passenger fare (in British pounds)                   |
| Cabin        | String      | Cabin number (many missing)                          |
| Embarked     | Categorical | Port of embarkation (C=Cherbourg, Q=Queenstown, S=Southampton) |

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Project
```bash
# If using Git
git clone https://github.com/your-username/titanic-eda.git
cd titanic-eda

# Or simply navigate to the project folder
cd CAP
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Launch Jupyter Notebook
```bash
jupyter notebook notebooks/titanic_eda.ipynb
```

### Step 5: Run All Cells
In Jupyter, go to **Kernel → Restart & Run All** to execute the complete analysis.

> ⚡ **Note:** The dataset is automatically downloaded if not present in the `data/` folder.

---

## 🔍 Analysis Process

The EDA follows a structured, step-by-step approach:

```
1. Data Acquisition     → Load/download the Titanic dataset
2. Data Overview        → Shape, dtypes, head/tail inspection
3. Missing Value Analysis → Identify & handle nulls (Age, Cabin, Embarked)
4. Duplicate Check      → Verify data integrity
5. Descriptive Statistics → Mean, median, std, quartiles
6. Univariate Analysis  → Distributions of individual features
7. Bivariate Analysis   → Relationships between pairs of variables
8. Multivariate Analysis → Complex interactions (heatmaps, pair plots)
9. Business Questions   → 10+ targeted analytical queries
10. Conclusions         → Key findings and recommendations
```

---

## 📈 Key Findings

| Finding | Insight |
|---------|---------|
| **Overall Survival Rate** | Only ~38% of passengers survived |
| **Gender Effect** | Women had ~74% survival vs ~19% for men |
| **Class Disparity** | 1st class: 63% survival, 3rd class: only 24% |
| **Age Factor** | Children under 10 had higher survival rates |
| **Fare Correlation** | Higher fare strongly correlates with survival |
| **Family Size** | Small families (2-4) survived more than solo travelers or large groups |
| **Embarkation Port** | Cherbourg passengers had highest survival rate |

---

## 🚀 Future Improvements

1. **Predictive Modeling** — Build a classification model (Logistic Regression, Random Forest) to predict survival
2. **Feature Engineering** — Create new features like title extraction from names, family size grouping
3. **Dashboard** — Build an interactive Plotly/Dash dashboard
4. **Deep Learning** — Apply neural networks for improved prediction accuracy
5. **Extended Dataset** — Incorporate additional Titanic records for more robust analysis
6. **NLP Analysis** — Mine passenger names and cabin data for hidden patterns

---

## 🛠️ Technologies Used

| Tool/Library | Purpose |
|---|---|
| **Python 3.x** | Core programming language |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Numerical computations |
| **Matplotlib** | Static visualizations |
| **Seaborn** | Statistical visualizations |
| **Jupyter Notebook** | Interactive development environment |

---

## 👤 Author

**Thiru**
*Data Analytics Intern*

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

---

*Last Updated: June 2026*
