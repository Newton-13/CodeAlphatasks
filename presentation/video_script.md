# 🎬 Video Script — Titanic EDA Project
## 2–3 Minute Project Explanation Video

**Estimated Duration:** 2 minutes 30 seconds  
**Pace:** ~120 words per minute  
**Total Words:** ~300 words  

---

## 🎤 Script

---

### [0:00 – 0:15] INTRO (Show: Title slide)

> "Hello! I'm Thiru, and this is my Exploratory Data Analysis project on the Titanic dataset, created as part of my Data Analytics Internship.

> In this brief walkthrough, I'll show you what I analyzed, what I discovered, and how I organized this project for real-world use."

---

### [0:15 – 0:40] DATASET & SETUP (Show: Dataset overview slide / README)

> "The Titanic dataset contains records of 891 passengers from the tragic 1912 voyage. Each record includes features like age, gender, ticket class, fare paid, and whether the passenger survived.

> I built this project using Python — with Pandas and NumPy for data processing, and Matplotlib and Seaborn for visualizations. The project is organized into source scripts, a Jupyter notebook, an outputs folder, and a presentation."

---

### [0:40 – 1:10] DATA CLEANING (Show: Missing values chart)

> "Before diving into analysis, I addressed data quality issues. The Cabin column was 77% missing, so I dropped it. Age had about 20% missing values — I filled those with the median age of 28 years, which is robust to outliers. Two missing Embarked values were filled with the most common port — Southampton.

> The result was a clean, analysis-ready dataset with 5 engineered features including family size, age group, and passenger title."

---

### [1:10 – 1:50] KEY FINDINGS (Show: Survival charts and heatmap)

> "Now, the most important part — what did the data reveal?

> Only 38.4% of passengers survived. But that average hides dramatic differences.

> Gender was the single strongest survival predictor. Women had a 74% survival rate — nearly four times the 19% rate for men. The 'Women and Children First' protocol was clearly enforced.

> Passenger class mattered enormously. First-class passengers survived at 63% — more than double the 24% rate in third class. Wealth determined lifeboat access.

> Interestingly, even third-class women outsurvived first-class men — confirming that gender dominated over economic class in the evacuation."

---

### [1:50 – 2:15] DEEPER INSIGHTS (Show: Correlation heatmap / family survival chart)

> "I also found that fare paid had a positive correlation of 0.26 with survival — confirming the class connection. Passengers traveling with small families of 2 to 4 people survived better than those traveling alone or in very large groups.

> And the embarkation port — Cherbourg passengers had a 55% survival rate, largely because they included a higher proportion of wealthy first-class travelers."

---

### [2:15 – 2:30] CONCLUSION (Show: Conclusions slide)

> "In summary — this project demonstrates how structured EDA can transform raw data into clear, actionable insights. Gender, class, and fare were the strongest predictors of survival.

> Future extensions include building a predictive ML model and an interactive dashboard.

> Thank you for watching — the full notebook and project code are in the repository. I hope this demonstrates my readiness for real-world data analytics work!"

---

## 📹 Recording Tips

| Tip | Detail |
|-----|--------|
| **Screen Setup** | Show Jupyter notebook running on one half, slides on the other |
| **Camera** | Face camera, well-lit from front |
| **Pace** | Speak clearly at 110–120 words/minute |
| **Pauses** | Brief pause when switching between slides |
| **Highlights** | Use mouse to point to key numbers on charts |
| **Background** | Clean, neutral background |
| **Duration** | Aim for 2:20–2:45 total |
| **Export** | Record at 1080p, export as MP4 |

---

## 🛠️ Recommended Recording Tools

- **OBS Studio** (free) — screen + camera recording
- **Loom** — easy browser-based recording, auto-uploads link
- **Camtasia** — professional editing if needed
- **PowerPoint / Google Slides** — use Presenter View for the deck

---

*Script prepared for Data Analytics Internship Submission — June 2026*
