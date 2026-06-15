# Infotact Data Analytics Internship 2026

## Group 7 – Cohort Retention & CLTV Analysis

---

## 👥 Team Members
| Name | GitHub | Branch | Role |
|------|--------|--------|------|
| Shahid | imshahidraza | shahid-dev | Team Lead |
| Mayan | Mayansharma280-blip | mayan-dev | Member |
| Srimati | Srimathi2000524-rgb | srimati-dev | Member |

---

## 📌 Project Overview
This project performs a deep-dive Cohort Analysis on an 
e-commerce electronics store dataset to understand user 
retention patterns and calculate Customer Lifetime Value (CLTV).
By grouping users based on their acquisition month, we identify 
exactly when users churn and provide data-backed recommendations 
to improve retention.

## 🎯 Business Objectives
- Identify when and why users churn
- Build a Cohort Retention Heatmap (Month 0 - Month 5)
- Calculate 12-month CLTV for different user segments
- Provide data-backed recommendations to improve retention

---

## 📊 Dataset
- **Source:** E-Commerce Events History in Electronics Store (Kaggle)
- **Link:** https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store
- **Size:** 885,129 rows × 9 columns
- **Period:** September 2020 – February 2021 (6 months)
- **Events:** view, cart, purchase

> ⚠️ As per Infotact's GitHub guidelines, the raw dataset is 
> not included in this repository. Download from the link above 
> and place in local `data/` folder.

### How to Set Up Dataset
1. Download dataset from Kaggle link above
2. Create a local `data/` folder in the repo root
3. Place the CSV file inside `data/` directory
4. Run notebooks in weekly order

---

## 🛠️ Tech Stack
- Python 3.x
- Pandas
- Seaborn / Matplotlib
- Jupyter Notebook
- GitHub for version control

---

## 📁 Project Structure
├── notebooks/

│   ├── week1_shahid.ipynb    # Data cleaning & EDA

│   ├── week1_mayan.ipynb     # Event & price analysis

│   ├── week1_srimati.ipynb   # Cohort month preparation

│   └── week1_merged.ipynb    # Combined Week 1 deliverable

├── outputs/                   # Charts and visualizations

├── data/                      # Raw data (gitignored)

├── .gitignore

└── README.md

## 📅 Week-wise Progress

### ✅ Week 1 (June 10-16): Data Cleaning & EDA

#### Day 1 — Data Loading & Missing Values
- Loaded dataset (885,129 rows, 9 columns)
- Dataset spans Sept 2020 – Feb 2021 (6 months)
- Event types: view (793,748) | cart (54,035) | purchase (37,346)
- Handled missing values:
  - category_code: 26.7% missing → filled with 'unknown'
  - brand: 24.0% missing → filled with 'unknown'
- Dropped 165 rows with missing user_session
- Cleaned shape: (884,964, 9)

#### Day 2 — Duplicate Removal
- Found 652 fully duplicate rows
- Removed duplicates → final cleaned shape: (884,312, 9)
- Dataset is now clean and ready for cohort analysis

#### Day 3 — Category, Brand & Funnel Analysis
- Top categories: videocards (116,606), telephone (84,291), printer (43,188)
- Top brands: asus (27,657), gigabyte (27,652), msi (24,863)
- **Bonus Conversion Funnel Analysis:**

| Stage | Unique Users | Conversion Rate |
|-------|-------------|-----------------|
| Viewed | 406,817 | - |
| Added to Cart | 36,948 | 9.08% |
| Purchased | 21,304 | 5.24% overall |

> 💡 Key Insight: Major drop-off at View→Cart stage (9.08%).
> Cart→Purchase is strong (57.66%), suggesting checkout experience
> is good but product discovery needs improvement.

### 🔄 Week 2 (June 17-23): Cohort Retention Matrix
- Coming soon...

### 🔄 Week 3 (June 24-30): CLTV Calculation
- Coming soon...

### 🔄 Week 4 (July 1-7): Visualization & Strategic Insights
- Coming soon...

---

## 🔑 Key Findings So Far
- Dataset spans 6 months — sufficient for Month 0-5 retention analysis
- PC components (videocards, motherboards, CPUs) dominate catalog
- Strong cart-to-purchase rate (57.66%) — good checkout experience
- Low view-to-cart rate (9.08%) — opportunity to improve product pages

---

## 📝 GitHub & Internship Compliance
- All commits follow semantic versioning (eda:, docs:, data:, feat:)
- Data files are gitignored — never pushed to GitHub
- Weekly progress tracked via GitHub Issues & Kanban board
- Each member works on their own branch (shahid-dev, mayan-dev, srimati-dev)