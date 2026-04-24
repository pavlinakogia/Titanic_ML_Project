# Titanic Survival Prediction — ML Classification

A beginner-friendly end-to-end machine learning project predicting 
passenger survival on the Titanic using classification algorithms.

---

## Project Structure

Titanic_ML_Project/
├── train.csv            # Raw dataset (Kaggle)

├── train_clean.csv      # Preprocessed dataset

├── eda.py               # Exploratory Data Analysis

├── preprocessing.py     # Data cleaning & feature engineering

├── model.py             # Model training & evaluation

├── visuals              # Plots

└── README.md            # This file

---

## What This Project Covers

- Exploratory Data Analysis (EDA) with visualisations
- Handling missing values and categorical encoding
- Training and comparing two classifiers:
  Logistic Regression and Random Forest
- Evaluation with Accuracy, F1-Score, and Confusion Matrix
- Feature Importance analysis

---

## Results

| Model               | Accuracy | F1-Score |
|---------------------|----------|----------|
| Logistic Regression | 80.4%    | 0.724    |
| Random Forest       | 80.4%    | 0.729    |

**Best model:** Random Forest (F1 = 0.729)

### Key Findings from EDA & Feature Importance
- **Sex** was the strongest categorical predictor — 
  women survived at a much higher rate than men
- **Fare & Age** were the top numerical features
- **1st class passengers** had significantly higher survival rates
- Embarked port had minimal predictive value

### Confusion Matrix (Random Forest)
- Correctly predicted 97/110 deaths
- Correctly predicted 47/69 survivors
- Main weakness: 22 survivors predicted as dead (False Negatives)

---

## Requirements

pip install pandas numpy matplotlib seaborn scikit-learn

---

## How to Run

Run the scripts in order:

1. python eda.py
2. python preprocessing.py
3. python model.py

---

