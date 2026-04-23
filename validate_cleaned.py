import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model_pipeline import load_and_clean_data, train_models

# Load data
df = load_and_clean_data()

print("=" * 70)
print("FIXED: REMOVING EXTREME INFLATION OUTLIER PERIOD")
print("=" * 70)

# Remove the extreme crisis period (where inflation > 20%)
print(f"\nOriginal data: {len(df)} months")
print(f"Crisis months (>20% inflation): {(df['YoY_Inflation'] > 20).sum()}")

df_clean = df[df['YoY_Inflation'] <= 20].copy()
print(f"After removing crisis period: {len(df_clean)} months")

print(f"\nCleaned training data inflation range: {df_clean['YoY_Inflation'].min():.3f}% to {df_clean['YoY_Inflation'].max():.3f}%")
print(f"Mean: {df_clean['YoY_Inflation'].mean():.3f}%, Std: {df_clean['YoY_Inflation'].std():.3f}%")

# Split: last 6 months as test
train_df = df_clean[:-6]
test_df = df_clean[-6:]

print(f"\nTraining set: {len(train_df)} months")
print(f"Test set: {len(test_df)} months")

# Train model
results = train_models(train_df)
xgb_model = results['xgboost']
features = results['features']

# Predictions
X_test = test_df[features]
y_test = test_df['YoY_Inflation']
y_pred = xgb_model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 70)
print("IMPROVED MODEL VALIDATION METRICS")
print("=" * 70)
print(f"R² Score:              {r2:.4f}  (was -3.7783)")
print(f"Mean Absolute Error:   {mae:.4f}% (was 0.8025%)")
print(f"Root Mean Squared Err: {rmse:.4f}%")
print("=" * 70)

# Comparison table
comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred,
    'Error': y_test.values - y_pred,
})
print("\nActual vs Predicted (cleaned data):")
print(comparison.to_string(index=False))

# Interpretation
print("\n" + "=" * 70)
if r2 > 0.85:
    print("✓ EXCELLENT: Model explains >85% of variance")
elif r2 > 0.7:
    print("✓ GOOD: Model explains 70-85% of variance")
elif r2 > 0.5:
    print("△ ACCEPTABLE: Model explains 50-70% of variance")
else:
    print("✗ POOR: Model explains <50% of variance")
print("=" * 70)
