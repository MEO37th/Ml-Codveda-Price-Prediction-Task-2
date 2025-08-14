# scripts/train_linear_regression.py

# ===== STEP 1: IMPORT LIBRARIES =====
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# ===== STEP 2: LOAD & INSPECT DATA =====
print(f"[INFO] Current working directory: {os.getcwd()}")
raw_path = "project_linear_regression/data/raw/house_prices.csv"
print(f"[INFO] Looking for dataset at: {raw_path}")
df = pd.read_csv(raw_path)
print("\n[INFO] Dataset shape:", df.shape)
print("\n[INFO] Columns:", df.columns.tolist())
print("\n[INFO] First few rows:")
print(df.head())
print("\n[INFO] Missing values:\n", df.isnull().sum())
print("\n[INFO] Data Summary:\n", df.describe())

# Use 'volume' as feature and 'close' as target for linear regression
sns.scatterplot(x='volume', y='close', data=df.sample(1000))  # Sample for visualization
plt.title("Stock Close Price vs Volume")
plt.xlabel("Volume")
plt.ylabel("Close Price")
plt.savefig("project_linear_regression/data/processed/scatter_plot.png")
plt.close()

# ===== STEP 5: SPLIT DATA =====
X = df[['volume']]
y = df['close']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"[INFO] Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# ===== STEP 6: TRAIN MODEL =====
model = LinearRegression()
model.fit(X_train, y_train)
print("\n[INFO] Model trained successfully.")

# ===== STEP 7: INTERPRET COEFFICIENTS =====
print(f"[MODEL] Slope: {model.coef_[0]:.2f}")
print(f"[MODEL] Intercept: {model.intercept_:.2f}")
print(f"[MODEL] Equation: close_price = {model.coef_[0]:.6f} * volume + {model.intercept_:.2f}")

# ===== STEP 8: EVALUATE MODEL =====
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"[METRICS] R² Score: {r2:.4f}")
print(f"[METRICS] Mean Squared Error: {mse:.2f}")

plt.scatter(X_test, y_test, color='blue', label='Actual', alpha=0.6)
plt.scatter(X_test, y_pred, color='red', label='Predicted', alpha=0.6)
plt.xlabel("Volume")
plt.ylabel("Close Price")
plt.title("Actual vs Predicted Stock Prices")
plt.legend()
plt.savefig("project_linear_regression/data/processed/predictions_plot.png")
plt.close()

# ===== STEP 9: SAVE MODEL =====
model_path = "project_linear_regression/models/linear_regression_model.joblib"
joblib.dump(model, model_path)
print(f"[INFO] Model saved at: {model_path}")
