import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def non_linear_regression():
    # -----------------------------------------------------------
    # PART A
    # -----------------------------------------------------------

    np.random.seed(1)
    N = 25
    x = np.linspace(0, 1, N)
    noise = np.random.uniform(-0.3, 0.3, N)
    y = np.sin(5 * np.pi * x) + noise

    poly = PolynomialFeatures(degree=9)
    data_matrix = poly.fit_transform(x.reshape(-1, 1))

    lambdas = [0,1e-9, 1e-6, 1e-3, 0.1]

    x_plot = np.linspace(0, 1, 300)
    X_plot_data_matrix = poly.transform(x_plot.reshape(-1, 1))

    plt.figure(figsize=(12, 8))
    plt.scatter(x, y, color="black", label="Training Data")

    for lam in lambdas:
        model = Ridge(alpha=lam)
        model.fit(data_matrix, y)
        y_pred = model.predict(X_plot_data_matrix)
        mse = mean_squared_error(y, model.predict(data_matrix))

        plt.plot(x_plot, y_pred, label=f"λ = {lam}, MSE = {mse:.3f}")

    plt.plot(x_plot, np.sin(5 * np.pi * x_plot), "--", color="gray", label="True Function")
    plt.title("Part A — Ridge Regression with Different λ Values")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid()

    # -----------------------------------------------------------
    # PART B
    # -----------------------------------------------------------
    rbf_number = [1, 5, 10, 50]
    plt.figure(figsize=(12, 10))
    plt.scatter(x, y, color="black", label="Training Data")

    for i in rbf_number:
        centers = np.linspace(0, 1, i)
        width = 1 / (2*i)

        X_rbf = build_rbf_matrix(x, centers, width)
        X_rbf_plot = build_rbf_matrix(x_plot, centers, width)

        w = np.linalg.pinv(X_rbf) @ y
        y_rbf_plot = X_rbf_plot @ w

        y_pred= X_rbf @ w
        mse_rbf = mean_squared_error(y,  y_pred)

        plt.plot(x_plot, y_rbf_plot, label=f"{i} RBFs, MSE={mse_rbf:.3f}")

    plt.plot(x_plot, np.sin(5 * np.pi * x_plot), "--", color="gray", label="True Function")
    plt.title("Part B — Non-linear Regression with RBFs")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid()
    plt.show()

def rbf(x, c, s):
    return np.exp(-(x - c)**2 / s )

def build_rbf_matrix(x, centers, width):
    return np.vstack([rbf(x, c, width) for c in centers]).T



def load_and_inspect_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    print("\nFirst 5 Rows")
    print(df.head())
    print("\nData Info")
    df.info()
    print("\nSummary Statistics")
    print(df.describe())
    return df


def analyzeForImputation(df: pd.DataFrame):
    print("\nFeature Analysis for Imputation")
    print(f"Mean Age: {df['Age'].mean():.2f}")
    print(f"Median Age: {df['Age'].median():.2f}\n")
    print(f"Mean Income: {df['Income'].mean():.2f}")
    print(f"Median Income: {df['Income'].median():.2f}\n")
    print(f"Mean Tenure: {df['Tenure'].mean():.2f}")
    print(f"Median Tenure: {df['Tenure'].median():.2f}\n")
    print(f"Mean SupportCalls: {df['SupportCalls'].mean():.2f}")
    print(f"Median SupportCalls: {df['SupportCalls'].median():.2f}\n")


def clean_missing_values(df):
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df['Income'] = df['Income'].fillna(df['Income'].median())
    df['Tenure'] = df['Tenure'].fillna(df['Tenure'].mean())
    df['SupportCalls'] = df['SupportCalls'].fillna(df['SupportCalls'].median())
    print("\nMissing Values After Imputation")
    print(df.isnull().sum())
    return df


def binning_smooth_median(df: pd.DataFrame, column: str, num_bins: int = 10):
    data_copy = df.copy()
    qbins = pd.qcut(data_copy[column], q=num_bins, labels=False, duplicates='drop')
    for b in range(int(qbins.max()) + 1):
        mask = qbins == b
        median_val = data_copy.loc[mask, column].median()
        data_copy.loc[mask, column] = median_val
    return data_copy

def logistic_regression():
    df = load_and_inspect_data("customer_data.csv")
    print("\nChecking for Missing Values")
    print(df.isnull().sum())
    analyzeForImputation(df)
    df = clean_missing_values(df)
    df = binning_smooth_median(df, "Income")
    df = binning_smooth_median(df, "SupportCalls")

    print("\nCleaned Data (WITHOUT NORMALIZATION) – Ready for Splitting")
    print(df.head())

    df.to_csv("customer_data_cleaned.csv", index=False)
    print("\nSaved cleaned dataset as: customer_data_cleaned.csv")

    df = df.drop(columns=["CustomerID"])
    X = df.drop("ChurnStatus", axis=1)
    y = df["ChurnStatus"]

    # Split data
    X_remaining, X_test, y_remaining, y_test = train_test_split(
        X, y, test_size=500, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_remaining, y_remaining, test_size=500, random_state=42
    )

    print("\nDataset Split Complete:")
    print("Training set size:", X_train.shape)
    print("Validation set size:", X_val.shape)
    print("Test set size:", X_test.shape)

    columnstoscale = ["Age", "Income", "Tenure", "SupportCalls"]

    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    scaler = StandardScaler()
    scaler.fit(X_train[columnstoscale])

    X_train_scaled[columnstoscale] = scaler.transform(X_train[columnstoscale])
    X_val_scaled[columnstoscale] = scaler.transform(X_val[columnstoscale])
    X_test_scaled[columnstoscale] = scaler.transform(X_test[columnstoscale])

    print("\nScaling complete!")
    print("X_train_scaled shape:", X_train_scaled.shape)
    print("X_val_scaled shape:", X_val_scaled.shape)
    print("X_test_scaled shape:", X_test_scaled.shape)

    results = {}

    print("\nRunning Linear Logistic Regression...")
    model = LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')
    model.fit(X_train_scaled, y_train)
    y_val_pred = model.predict(X_val_scaled)

    results["degree_1"] = {
        "val_acc": accuracy_score(y_val, y_val_pred),
        "val_prec": precision_score(y_val, y_val_pred),
        "val_rec": recall_score(y_val, y_val_pred)
    }

    print("\nRunning Polynomial Logistic Regression degree = 2...")
    poly2 = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly2 = poly2.fit_transform(X_train_scaled)
    X_val_poly2 = poly2.transform(X_val_scaled)

    model2 = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs')
    model2.fit(X_train_poly2, y_train)
    y_val_pred2 = model2.predict(X_val_poly2)

    results["degree_2"] = {
        "val_acc": accuracy_score(y_val, y_val_pred2),
        "val_prec": precision_score(y_val, y_val_pred2),
        "val_rec": recall_score(y_val, y_val_pred2)
    }

    print("\nRunning Polynomial Logistic Regression degree = 5...")
    poly5 = PolynomialFeatures(degree=5, include_bias=False)
    X_train_poly5 = poly5.fit_transform(X_train_scaled)
    X_val_poly5 = poly5.transform(X_val_scaled)

    model5 = LogisticRegression(C=1.0, max_iter=5000, solver='lbfgs')
    model5.fit(X_train_poly5, y_train)
    y_val_pred5 = model5.predict(X_val_poly5)

    results["degree_5"] = {
        "val_acc": accuracy_score(y_val, y_val_pred5),
        "val_prec": precision_score(y_val, y_val_pred5),
        "val_rec": recall_score(y_val, y_val_pred5)
    }

    print("\nRunning Polynomial Logistic Regression degree = 9...")
    poly9 = PolynomialFeatures(degree=9, include_bias=False)
    X_train_poly9 = poly9.fit_transform(X_train_scaled)
    X_val_poly9 = poly9.transform(X_val_scaled)

    model9 = LogisticRegression(C=1.0, max_iter=8000, solver='lbfgs')
    model9.fit(X_train_poly9, y_train)
    y_val_pred9 = model9.predict(X_val_poly9)

    results["degree_9"] = {
        "val_acc": accuracy_score(y_val, y_val_pred9),
        "val_prec": precision_score(y_val, y_val_pred9),
        "val_rec": recall_score(y_val, y_val_pred9)
    }

    print("\n=== FINAL RESULTS SUMMARY ===")
    for key, value in results.items():
        print(f"{key}: {value}")

    from sklearn.metrics import roc_curve, auc

    y_val_prob5 = model5.predict_proba(X_val_poly5)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_val, y_val_prob5)
    roc_auc = auc(fpr, tpr)

    print("\nAUC Score (Validation):", roc_auc)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("ROC Curve — Polynomial Logistic Regression (Degree 5)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

    print("\n=== TESTING POLYNOMIAL LOGISTIC REGRESSION (DEGREE = 5) ===")

    X_test_poly5 = poly5.transform(X_test_scaled)
    y_test_pred = model5.predict(X_test_poly5)  # threshold still 0.5

    print(f"\nTest Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Test Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"Test Recall:    {recall_score(y_test, y_test_pred):.4f}")

    # ROC on test set
    y_test_probs = model5.predict_proba(X_test_poly5)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_test_probs)
    roc_auc = auc(fpr, tpr)

    print(f"\nAUC Score: {roc_auc:.4f}")

    print("\n\n=== VALIDATION THRESHOLD ANALYSIS (DEGREE = 5) ===")

    # Probabilities from degree-5 model (already computed earlier)
    y_val_probs = model5.predict_proba(X_val_poly5)[:, 1]

    # Thresholds to test
    thresholds_to_test = {
        "Default (0.5)": 0.50,
        "Near-Ideal (0.776)": 0.776,
        "High-Recall (0.011)": 0.011
    }

    threshold_metrics = {}

    for name, thr in thresholds_to_test.items():
        y_pred_thr = (y_val_probs >= thr).astype(int)

        acc = accuracy_score(y_val, y_pred_thr)
        prec = precision_score(y_val, y_pred_thr)
        rec = recall_score(y_val, y_pred_thr)

        threshold_metrics[name] = (acc, prec, rec)

        print(f"\n--- {name} ---")
        print(f"Threshold = {thr}")
        print(f"Accuracy  = {acc:.4f}")
        print(f"Precision = {prec:.4f}")
        print(f"Recall    = {rec:.4f}")

    from sklearn.metrics import roc_curve, auc

    fpr, tpr, thr_all = roc_curve(y_val, y_val_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

    # --- Mark the three selected thresholds on the ROC ---
    for name, thr in thresholds_to_test.items():
        # Find closest threshold index in thr_all
        idx = (abs(thr_all - thr)).argmin()
        plt.scatter(fpr[idx], tpr[idx], color='red', s=60, label=f"{name} (thr={thr})")

    plt.title("ROC Curve — Highlighted Thresholds (Degree 5 Model)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

def main():
    non_linear_regression()
    logistic_regression()



if __name__ == "__main__":
    main()
