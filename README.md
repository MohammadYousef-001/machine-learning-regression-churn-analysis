# Machine Learning: Non-Linear Regression & Customer Churn Prediction

## 📌 Description
This project explores two important machine learning problems:

1. Non-linear regression using synthetic sinusoidal data  
2. Customer churn prediction using logistic regression models  

The project focuses on understanding model behavior, overfitting vs underfitting, and how model complexity and decision thresholds affect performance.

---

## 🎯 Objectives

- Compare Polynomial Ridge Regression vs RBF Regression  
- Analyze model flexibility and generalization  
- Build churn prediction models  
- Perform model selection using validation data  
- Optimize classification threshold based on business needs  

---

# ⚙️ Part 1: Non-Linear Regression

## 📊 Dataset
- 25 synthetic data points generated from:
  
  y = sin(5πx) + noise  

- Noise added from uniform distribution  
- Polynomial feature expansion up to degree 9  

👉 Dataset generation described in the report :contentReference[oaicite:0]{index=0}  

---

## 🧠 Models

### 1. Polynomial Ridge Regression
- Uses degree-9 polynomial features  
- Regularization parameter λ controls smoothness  
- Small λ → overfitting  
- Large λ → underfitting  

### 2. RBF Regression
- Uses localized radial basis functions  
- Number of RBFs controls model complexity  

---

## 📊 Results

- 1 RBF → underfitting  
- 5 RBFs → improved fit  
- 10 RBFs → best balance (low error)  
- 50 RBFs → overfitting  

👉 As shown in results section :contentReference[oaicite:1]{index=1}  

---

## 🧠 Key Insight

- RBF handles non-linear patterns better  
- Polynomial regression struggles with oscillatory functions  

---

# ⚙️ Part 2: Customer Churn Prediction

## 📊 Dataset
- 3,500 customer records  
- Features include:
  - Age  
  - Income  
  - Tenure  
  - Support Calls  
  - Product Type  

👉 Dataset overview shown in report :contentReference[oaicite:2]{index=2}  

---

## 🔧 Preprocessing

- Train / Validation / Test split:
  - 2500 / 500 / 500  
- StandardScaler normalization applied  
- Only numerical features normalized  

---

## 🧠 Models

### 1. Linear Logistic Regression
- Uses original features  

### 2. Polynomial Logistic Regression
- Degrees tested: 2, 5, 9  
- Captures non-linear relationships  

---

## 📊 Model Selection

- Degree 5 selected as best model  
- Best balance of accuracy, precision, and recall  

👉 Based on validation results :contentReference[oaicite:3]{index=3}  

---

## 📈 Final Test Results (Degree 5)

- Accuracy: 0.988  
- Precision: 0.7917  
- Recall: 0.95  
- AUC Score: 0.9939  

👉 From evaluation section :contentReference[oaicite:4]{index=4}  

---

## ⚡ Threshold Optimization

Different thresholds were tested:

- Default (0.5) → balanced  
- High-recall (~0.011) → detects more churners  

👉 Used when missing churners is costly  

---

## 🧠 Key Insights

- Model complexity must be tuned carefully  
- Validation is essential for model selection  
- RBF outperforms polynomial for non-linear data  
- High recall is preferred in churn prediction  
- Threshold selection depends on business goals  

---

## 🛠️ Technologies Used

- Python  
- NumPy  
- Scikit-learn  
- Matplotlib  

---

## ▶️ How to Run

```bash
python main.py
