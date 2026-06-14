# Infotact Data Analytics Internship 2026

## Group 7 – Cohort Retention & CLTV Analysis

### Team Members
- Shahid (Team Lead)
- Srimati
- Mayan

## Project Overview
This project focuses on performing Cohort Retention Analysis and Customer Lifetime Value (CLTV) calculations using transactional datasets.

## Internship Timeline
- Week 1: Data Cleaning and Wrangling
- Week 2: Cohort Retention Matrix
- Week 3: CLTV Calculation
- Week 4: Visualization and Strategic Insights

## Tech Stack
- Python
- Pandas
- Jupyter Notebook
- SQL
- Matplotlib / Seaborn
- Git & GitHub

Dataset Instructions
This project uses the ecommerce-events-history-in-electronics-store dataset from Kaggle.

As per Infotact's GitHub guidelines, the raw dataset is not included in this repository to maintain proper data handling practices.

Dataset Source
Kaggle Dataset: https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store

How to Use

1. Download the dataset from the Kaggle link above.
2. Create a local data/ folder if it does not already exist.
3. Place the downloaded dataset file inside the data/ directory.
4. Run the notebooks and scripts using the local dataset copy.

Note
The dataset is intentionally excluded from GitHub using .gitignore in compliance with Infotact Technical Internship guidelines, which prohibit uploading raw datasets to public or private repositories.

## Day 1 Summary
- Loaded dataset (885,129 rows, 9 columns)
- Dataset spans Sept 2020 - Feb 2021 (6 months)
- Event types: view (793,748), cart (54,035), purchase (37,346)
- Handled missing values in category_code (26.7%) and brand (24.0%) — filled with 'unknown'
- Dropped 165 rows with missing user_session
- Final cleaned shape: (884,964, 9)

## Day 2 Summary - Duplicate Removal
- Found 652 fully duplicate rows
- Removed duplicates → final cleaned shape: (884,312, 9)
- Dataset is now clean and ready to analyse