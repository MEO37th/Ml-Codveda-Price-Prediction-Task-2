# scripts/predict.py

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# === 1. Load the trained model ===
model_path = "models/linear_regression_model.joblib"
model = joblib.load(model_path)

# === 2. Provide new data for prediction ===
new_data = pd.DataFrame({
    'volume': [1000000, 5000000, 10000000]
})

# === 3. Predict prices ===
predictions = model.predict(new_data)
new_data['predicted_price'] = predictions

# === 4. Display results in terminal ===
for volume, price in zip(new_data['volume'], predictions):
    print(f"Volume {volume:,} → Predicted Close Price: ${price:.2f}")

# === 5. Create scatter plot with trend line ===
plt.figure(figsize=(8, 5))

# Scatter points
plt.scatter(new_data['volume'], new_data['predicted_price'], color='red', s=100, label='Predicted Prices')

# Trend line
z = np.polyfit(new_data['volume'], new_data['predicted_price'], 1)  # 1 = linear
p = np.poly1d(z)
plt.plot(new_data['volume'], p(new_data['volume']), "b--", label='Trend Line')

# Labels, title, grid
plt.xlabel("Volume", fontsize=12)
plt.ylabel("Predicted Close Price", fontsize=12)
plt.title("Volume vs Predicted Close Price", fontsize=14)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# Annotate points
for i, row in new_data.iterrows():
    plt.annotate(f"${row['predicted_price']:.2f}",
                 (row['volume'], row['predicted_price']),
                 textcoords="offset points", xytext=(0,10), ha='center')

plt.tight_layout()

# === 6. Save plot as PNG ===
output_dir = "plots"
os.makedirs(output_dir, exist_ok=True)
plot_path = os.path.join(output_dir, "predictions_plot.png")
plt.savefig(plot_path, dpi=300)
print(f"\n📊 Plot saved to: {plot_path}")

# === 7. Show plot ===
plt.show()
