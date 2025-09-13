# Breast Cancer Classification

## Overview
Classify breast cancer tumors as **malignant** or **benign** using the Breast Cancer Wisconsin dataset. Multiple machine learning models are implemented, compared, and tuned to select the best performer.

---

## Dataset
- Source: `sklearn.datasets.load_breast_cancer`  
- Samples: 569, Features: 30 numeric  
- Target: `malignant (0)` / `benign (1)`  
- Preprocessing:
  - Checked for null values → none
  - All numeric → no encoding needed
  - Standardized features using `StandardScaler`

---

## Models Implemented
- Logistic Regression  
- K-Nearest Neighbors (KNN)  
- Naive Bayes  
- Support Vector Machine (SVM)  
- Decision Tree  
- Random Forest  
- AdaBoost  
- Gradient Boosting  

---

## Workflow
1. **Train-test split** & feature scaling  
2. **Baseline evaluation** of all models  
3. **Hyperparameter tuning** for top models (Logistic Regression, SVM, Random Forest, Gradient Boosting) using `GridSearchCV`  
4. **Evaluation of tuned models** on test set  
5. **Model selection** → Logistic Regression performed best  
6. **Cross-validation** → mean F1 score ~0.984 (no overfitting)  
7. **Deployment** → model retrained on full dataset and saved

---

## Metrics (Logistic Regression)
- Train F1 Score: 0.986  
- 5-Fold CV Mean F1: 0.984  
- Test F1 Score: 0.986  
- ROC-AUC: 0.995  

---

## How to Use
1. Load the saved model:
```python
import joblib
model = joblib.load("logistic_regression_model.pkl")