"""
Sales Prediction Project
------------------------
This script predicts product sales based on advertising spending 
across different platforms (TV, Radio, Newspaper).

Steps:
1. Load dataset
2. Explore features and target variable
3. Train multiple ML models
4. Compare performance metrics
5. Save best model + predictions

Author: <PEEYUSH CHAUDHARY>
"""

# === Imports ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import dump

# === Step 1: Load the dataset ===
data = pd.read_csv("advertising.csv")
print("Dataset Preview:\n", data.head(), "\n")

# Features (independent variables)
features = data[["TV", "Radio", "Newspaper"]]
# Target (dependent variable)
target = data["Sales"]

# === Step 2: Split into train and test ===
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=101
)

# === Step 3: Define candidate models ===
candidate_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1),
    "Random Forest": RandomForestRegressor(n_estimators=120, random_state=101),
}

# === Step 4: Train and evaluate ===
results_summary = {}
for model_name, model in candidate_models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results_summary[model_name] = {"MAE": mae, "RMSE": rmse, "R2": r2}

    print(f"📊 {model_name}")
    print(f"   MAE : {mae:.3f}")
    print(f"   RMSE: {rmse:.3f}")
    print(f"   R²  : {r2:.3f}\n")

# === Step 5: Pick the best model (by R² score) ===
best_model_name = max(results_summary, key=lambda x: results_summary[x]["R2"])
best_model = candidate_models[best_model_name]
final_predictions = best_model.predict(X_test)

print(f"✅ Best Model Selected: {best_model_name}")

# === Step 6: Save predictions and model ===
output_df = pd.DataFrame(
    {"Actual_Sales": y_test.values, "Predicted_Sales": final_predictions}
)
output_df.to_csv("sales_results.csv", index=False)
dump(best_model, f"trained_model_{best_model_name.replace(' ', '_')}.pkl")

print("\n✔ Predictions saved to 'sales_results.csv'")
print(f"✔ Best model saved as 'trained_model_{best_model_name.replace(' ', '_')}.pkl'")

# === Step 7: Plot results ===
plt.figure(figsize=(6, 6))
plt.scatter(y_test, final_predictions, color="blue", alpha=0.6, edgecolor="k")
plt.xlabel("True Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted Sales ({best_model_name})")
min_val, max_val = min(y_test.min(), final_predictions.min()), max(y_test.max(), final_predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--")
plt.tight_layout()
plt.show()

