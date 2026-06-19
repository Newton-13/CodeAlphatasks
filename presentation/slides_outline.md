# 🚢 Titanic EDA — Presentation Outline
## Data Analytics Internship Project | 8-Slide Deck

---

## 📌 Slide 1: Title Slide

**Title:** Exploratory Data Analysis of the Titanic Dataset  
**Subtitle:** Uncovering Survival Patterns Using Data Analytics  
**Author:** Thiru | Data Analytics Intern  
**Date:** June 2026  

**Visual:** High-quality image of the RMS Titanic  
**Design:** Dark navy background with gold accents, clean sans-serif font

---

## 📌 Slide 2: Project Overview & Objectives

**Title:** Project Overview

**Content:**
- **Dataset:** Titanic passenger data — 891 records, 12 features
- **Goal:** Identify key factors that influenced survival outcomes
- **Tools Used:** Python · Pandas · NumPy · Matplotlib · Seaborn · Jupyter

**Objectives:**
1. Understand data structure and quality
2. Handle missing values systematically
3. Perform statistical analysis and visualization
4. Answer 12 business/analytical questions
5. Generate actionable insights

**Visual:** Icons for each tool used (Python, Jupyter, Pandas logos)

---

## 📌 Slide 3: Dataset Overview & Data Quality

**Title:** The Data — What We're Working With

**Left Panel — Dataset Summary:**

| Feature | Details |
|---------|---------|
| Records | 891 passengers |
| Features | 12 columns |
| Target | Survived (0/1) |
| Missing Values | Age (20%), Cabin (77%) |

**Right Panel — Missing Value Chart:**  
*(Embed: `missing_values_analysis.png`)*

**Key Points:**
- Cabin dropped (77% missing)
- Age filled with median (28.0 years)
- Embarked filled with mode (Southampton)
- No duplicate rows found

---

## 📌 Slide 4: Univariate Analysis — Who Were the Passengers?

**Title:** Passenger Demographic Profile

**4-panel layout:**

| Panel | Chart | Key Insight |
|-------|-------|-------------|
| Top-Left | Age Histogram | Most passengers aged 20–40 |
| Top-Right | Gender Bar Chart | 65% Male, 35% Female |
| Bottom-Left | Class Bar Chart | 55% 3rd class passengers |
| Bottom-Right | Embarkation Pie | 72% boarded at Southampton |

**Visual:** *(Embed: `categorical_distributions.png`)*

**Overall Survival Rate:** 🔴 **38.4% survived** | 🟢 61.6% did not

---

## 📌 Slide 5: Bivariate Analysis — What Drove Survival?

**Title:** The Survival Story — Key Factors

**3-column layout:**

**Column 1 — Gender Effect:**
- Women: **74.2%** survival
- Men: **18.9%** survival
- *(Embed: `survival_by_sex.png`)*

**Column 2 — Class Effect:**
- 1st Class: **62.7%**
- 2nd Class: **47.3%**
- 3rd Class: **24.2%**
- *(Embed: `survival_by_pclass.png`)*

**Column 3 — Fare Effect:**
- Avg Fare (Survived): £48.40
- Avg Fare (Not Survived): £22.12
- Correlation: **+0.257**

**Key Message:** "Your gender and your wallet determined your fate."

---

## 📌 Slide 6: Multivariate Analysis — Deeper Patterns

**Title:** When Multiple Factors Combine

**Left Panel — Gender × Class Heatmap:**  
*(Embed: `gender_class_heatmap.png`)*

| | 1st Class | 2nd Class | 3rd Class |
|--|-----------|-----------|-----------|
| Female | 96.8% | 92.1% | 50.0% |
| Male | 36.9% | 15.7% | 13.5% |

**Right Panel — Correlation Heatmap:**  
*(Embed: `correlation_heatmap.png`)*

**Strongest correlates with survival:**
1. Pclass: -0.34
2. Fare: +0.26
3. FamilySize: +0.02

**Key Insight:** Even 3rd class women (50%) survived more than 1st class men (36.9%)

---

## 📌 Slide 7: Business Questions — 12 Key Answers

**Title:** Answering the Important Questions

**Two-column layout of Q&A cards:**

| # | Question | Finding |
|---|----------|---------|
| Q1 | Overall survival rate? | **38.4%** |
| Q2 | Gender impact? | Women 4× more likely to survive |
| Q3 | Best-surviving class? | **1st class** (62.7%) |
| Q4 | Children vs adults? | Children: **~54%** survival |
| Q5 | Fare correlation? | **+0.257** — significant positive |
| Q6 | Family size sweet spot? | Families of **2–4** survived best |
| Q7 | Gender × Class? | Gender dominated class |
| Q8 | Port effect? | Cherbourg: **55.4%** survival |
| Q9 | Alone vs family? | Family: **+10%** advantage |
| Q10 | Title/status effect? | Mrs/Miss: **79–82%** survival |
| Q11 | Class wealth gap? | 1st class paid **7× more** fare |
| Q12 | Siblings/spouse effect? | 1 companion = best odds |

---

## 📌 Slide 8: Conclusions & Future Work

**Title:** Key Takeaways & Next Steps

**Major Findings:**

🔵 **Gender was the #1 survival factor**  
The "Women and Children First" protocol was rigorously enforced

🔴 **Class created life-or-death inequality**  
3rd class passengers had just 24% survival vs 63% for 1st class

💛 **Fare is a strong survival proxy**  
Wealthier passengers had greater access to lifeboats

🟢 **Small families survived best**  
Solo travelers and very large groups had lower survival odds

---

**Future Improvements:**

| Priority | Enhancement |
|----------|-------------|
| 🚀 High | Build ML predictive model (Random Forest, XGBoost) |
| 📊 High | Interactive Plotly/Dash dashboard |
| 🔧 Medium | Advanced feature engineering (cabin deck, social groups) |
| 🌍 Low | Expand to full Titanic passenger dataset (2,224 records) |

---

**Closing Quote:**  
*"Data is the compass — it doesn't tell you where to go, but it shows you where you've been."*

---

## 🎨 Design Guidelines

- **Primary Color:** Navy Blue `#1A1A2E`
- **Accent Color:** Gold `#F4A261`
- **Success/Survived:** Emerald Green `#2ECC71`
- **Danger/Not Survived:** Crimson `#E74C3C`
- **Font (Title):** Montserrat Bold
- **Font (Body):** Inter Regular
- **Chart Style:** Clean white cards with subtle shadows
- **Transitions:** Fade between slides, smooth data reveals

---

*Presentation prepared for Data Analytics Internship Submission — June 2026*
