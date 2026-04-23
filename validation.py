import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model_pipeline import load_and_clean_data, train_models

# Load and split data
df = load_and_clean_data()
train_df = df[:-6]  # All but last 6 months
test_df = df[-6:]   # Last 6 months (hold-out test set)

# Train model
results = train_models(train_df)
xgb_model = results['xgboost']
features = results['features']

# Get predictions
X_test = test_df[features]
y_test = test_df['YoY_Inflation']
y_pred = xgb_model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print("=" * 50)
print("MODEL VALIDATION METRICS")
print("=" * 50)
print(f"R² Score:              {r2:.4f}  (0-1, higher is better)")
print(f"Mean Absolute Error:   {mae:.4f}% (inflation points)")
print(f"Root Mean Squared Err: {rmse:.4f}%")
print(f"Mean Absolute % Error: {mape:.2f}%")
print("=" * 50)

# Show actual vs predicted
comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred,
    'Error': y_test.values - y_pred,
    'Error%': ((y_test.values - y_pred) / y_test.values * 100).round(2)
})
print("\nActual vs Predicted:")
print(comparison)

# Interpretation
print("\n" + "=" * 50)
if r2 > 0.85:
    print("✓ GOOD MODEL: Explains >85% of inflation variance")
elif r2 > 0.7:
    print("△ ACCEPTABLE: Explains 70-85% of variance")
else:
    print("✗ POOR MODEL: Explains <70% of variance")
print("=" * 50)
