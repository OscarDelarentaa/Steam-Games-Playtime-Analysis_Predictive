# Steam Games Playtime & Price Predictive Analysis

A predictive machine learning project exploring the relationship between Steam game user engagement metrics (`author_playtime_forever`, `votes_up`) and game pricing (`price`) using a Decision Tree Regressor.

## Project Overview

This repository contains data cleaning scripts, model visualization code, and output figures evaluating how player engagement and review volume correlate with and predict game price on Steam.

### Key Findings from Current Visualizations
- **Feature Importance (`feature_importance.png`)**: `author_playtime_forever` accounts for the vast majority (~97%) of the Decision Tree's predictive importance, with `votes_up` contributing the remaining ~3%.
- **Model Behavior (`pred_vs_actual.png`)**: A `DecisionTreeRegressor` (`max_depth=6`) trained on playtime and upvote counts predicts prices clustered roughly between `2000` and `3300` (in base currency units/cents) across actual price tiers up to `8000`, indicating limited variance explained by engagement features alone.

---

## Repository Structure

```text
Steam-Games-Playtime-Analysis_Predictive-main/
├── clean.py                 # Loads Report2csv.csv, selects relevant columns, and drops missing values
├── Figures.py               # Fits a DecisionTreeRegressor (max_depth=6) and exports evaluation plots
├── feature_importance.png   # Horizontal bar chart of Decision Tree feature importances
├── pred_vs_actual.png       # Scatter plot comparing actual vs. predicted game prices
└── README.md                # Project documentation
```

---

## Prerequisites & Installation

Ensure you have Python 3.8+ installed along with the required data science libraries:

```bash
pip install pandas matplotlib scikit-learn
```

---

## Usage

1. **Data Cleaning (`clean.py`)**
   Place the raw dataset `Report2csv.csv` in the project root directory and run:
   ```bash
   python clean.py
   ```
   This filters the dataset to `votes_up`, `author_playtime_forever`, and `price`, removes rows with missing values, and prints summary diagnostics.

2. **Model Training & Visualization (`Figures.py`)**
   Ensure a `Train.py` module exposing `X_train`, `y_train`, `X_test`, and `y_test` is available in the working directory, then run:
   ```bash
   python Figures.py
   ```
   This fits a `DecisionTreeRegressor(max_depth=6, random_state=42)` and saves:
   - `pred_vs_actual.png`
   - `feature_importance.png`

---

## Notes & Future Improvements
- **Missing Modules / Data**: `Report2csv.csv` (raw data) and `Train.py` (train/test split logic) are referenced by `clean.py` and `Figures.py` respectively, and should be included or configured locally before execution.
- **Model Exploration**: Expanding feature engineering (e.g., genres, release date, positive/negative review ratios) and testing ensemble models (Random Forest, Gradient Boosting) may improve prediction accuracy across higher price tiers.
