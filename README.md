# Credit Card Fraud Detection Using Machine Learning

## Overview

This project focuses on detecting fraudulent credit card transactions using Machine Learning techniques. The dataset is highly imbalanced, where fraudulent transactions are significantly fewer than legitimate transactions. To address this issue, SMOTE (Synthetic Minority Over-sampling Technique) is used for balancing the dataset.

The project applies data preprocessing, visualization, feature scaling, model training, and evaluation using Logistic Regression and XGBoost.

---

# Features

* Data preprocessing and cleaning
* Fraud vs legitimate transaction visualization
* Handling imbalanced datasets using SMOTE
* Feature scaling using StandardScaler
* Machine Learning model training
* Fraud prediction probability generation
* Performance evaluation using:

  * Accuracy
  * F1-Score
  * Confusion Matrix
  * Classification Report

---

# Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Imbalanced-learn
* XGBoost

---

# Dataset

The dataset contains anonymized credit card transactions.

Features include:

* Time
* Amount
* PCA transformed features (V1 to V28)
* Class

  * `0` → Legitimate Transaction
  * `1` → Fraudulent Transaction

---

# Project Workflow

## 1. Data Loading

Load the dataset using Pandas.

```python
import pandas as pd

df = pd.read_csv("creditcard.csv")
```

---

## 2. Exploratory Data Analysis

Visualize fraud and legitimate transactions.

```python
sns.countplot(x='Class', data=df)
```

Plot transaction amount distribution.

```python
sns.histplot(df['Amount'], bins=50)
```

---

## 3. Feature and Target Separation

```python
X = df.drop(columns='Class')
y = df['Class']
```

---

## 4. Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

## 5. Feature Scaling

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

---

## 6. Handling Imbalanced Data

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_smote, y_smote = smote.fit_resample(X_train, y_train)
```

---

## 7. Logistic Regression Model

```python
from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression()

lr_model.fit(X_smote, y_smote)
```

---

## 8. XGBoost Model

```python
from xgboost import XGBClassifier

xgb_model = XGBClassifier()

xgb_model.fit(X_smote, y_smote)
```

---

## 9. Model Evaluation

```python
from sklearn.metrics import classification_report

y_pred = lr_model.predict(X_test)

print(classification_report(y_test, y_pred))
```

---

# Results

The models successfully identify fraudulent transactions with high recall and F1-score. SMOTE significantly improves fraud detection performance by balancing the dataset.

---

# Installation

Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost
```

---

# Future Improvements

* Hyperparameter tuning
* Deep learning approaches
* Real-time fraud detection system
* Model deployment using Flask or FastAPI

---

# Conclusion

This project demonstrates how Machine Learning techniques can effectively detect fraudulent credit card transactions. By combining preprocessing, SMOTE balancing, and classification algorithms, the system achieves strong fraud detection performance on imbalanced datasets.
