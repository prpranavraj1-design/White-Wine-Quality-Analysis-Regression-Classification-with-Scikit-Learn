# White Wine Quality Analysis: Regression & Classification with Scikit-Learn

An exploratory data analysis and baseline machine learning project in Python that examines physicochemical attributes of white wine and builds `scikit-learn` pipelines to predict wine quality.

## Dataset Overview
- **Source:** White Wine Quality dataset (`white wine quality.csv`)
- **Initial Records:** 4,898 rows × 12 columns (11 input features + `quality` target)
- **Cleaned Records:** 3,961 unique rows after duplicate removal, with 0 missing values
- **Features:** `fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, `alcohol`
- **Targets:**
  - **Regression:** Continuous `quality` score
  - **Binary Classification:** High-quality indicator (`quality >= 7` labeled as `1`, otherwise `0`)

## Workflow & Models
1. **Data Cleaning & Inspection:** Checked data types, missing values, and duplicate entries using `pandas`.
2. **Regression Pipeline:** Standardized features with `StandardScaler` and trained a `LinearRegression` model on an 80/20 train-test split.
3. **Classification Pipeline:** Stratified an 80/20 train-test split on `quality_category` and trained a `StandardScaler` + `LogisticRegression(max_iter=1000)` pipeline, evaluated with a confusion matrix, classification report, and ROC-AUC.

## Tech Stack
- **Language:** Python 3
- **Data & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`Pipeline`, `make_pipeline`, `StandardScaler`, `LinearRegression`, `LogisticRegression`, metrics)

## Setup & Usage
1. Clone the repository and place `white wine quality.csv` in a `data/` directory (and update the file path in the notebook if needed).
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
