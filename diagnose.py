import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from model_pipeline import load_and_clean_data, train_models

# Load data
df = load_and_clean_data()

print("=" * 70)
print("DIAGNOSIS: WHY IS R² NEGATIVE?")
print("=" * 70)

# 1. Check data distribution
print("\n1. DATA DISTRIBUTION:")
print(f"   Total months available: {len(df)}")
print(f"   Training set (6 months before): {len(df[:-6])}")
print(f"   Test set (last 6 months): {len(df[-6:])}")

train_df = df[:-6]
test_df = df[-6:]

print(f"\n   Training data inflation range: {train_df['YoY_Inflation'].min():.3f}% to {train_df['YoY_Inflation'].max():.3f}%")
print(f"   Training data inflation mean:  {train_df['YoY_Inflation'].mean():.3f}%")
print(f"   Training data inflation std:   {train_df['YoY_Inflation'].std():.3f}%")

print(f"\n   Test data inflation range:     {test_df['YoY_Inflation'].min():.3f}% to {test_df['YoY_Inflation'].max():.3f}%")
print(f"   Test data inflation mean:      {test_df['YoY_Inflation'].mean():.3f}%")
print(f"   Test data inflation std:       {test_df['YoY_Inflation'].std():.3f}%")

# 2. Check if there's a structural break
print(f"\n2. STRUCTURAL BREAK CHECK:")
print(f"   Last value in training: {train_df['YoY_Inflation'].iloc[-1]:.3f}%")
print(f"   First value in test:    {test_df['YoY_Inflation'].iloc[0]:.3f}%")
print(f"   Jump: {test_df['YoY_Inflation'].iloc[0] - train_df['YoY_Inflation'].iloc[-1]:.3f}%")

# 3. Train and check predictions
print(f"\n3. MODEL PREDICTIONS vs ACTUAL:")
results = train_models(train_df)
xgb_model = results['xgboost']
features = results['features']

X_test = test_df[features]
y_test = test_df['YoY_Inflation']
y_pred = xgb_model.predict(X_test)

comparison = pd.DataFrame({
    'Date': test_df.index,
    'Actual': y_test.values,
    'Predicted': y_pred,
    'Error': y_test.values - y_pred,
})
print(comparison.to_string(index=False))

# 4. Baseline comparison
baseline_pred = np.full_like(y_pred, train_df['YoY_Inflation'].mean())
baseline_mae = mean_absolute_error(y_test, baseline_pred)
model_mae = mean_absolute_error(y_test, y_pred)

print(f"\n4. BASELINE COMPARISON:")
print(f"   'Always predict mean' MAE:  {baseline_mae:.4f}%")
print(f"   Your model MAE:             {model_mae:.4f}%")
if model_mae > baseline_mae:
    print(f"   ✗ Model is {((model_mae/baseline_mae - 1)*100):.1f}% WORSE than baseline!")
else:
    print(f"   ✓ Model is {((1 - model_mae/baseline_mae)*100):.1f}% better than baseline")

# 5. Check for data issues in features
print(f"\n5. FEATURE QUALITY CHECK:")
print(f"   Number of features used: {len(features)}")
print(f"   NaN values in test features: {X_test.isna().sum().sum()}")
print(f"   Inf values in test features: {np.isinf(X_test.values).sum()}")

print("\n" + "=" * 70)
print("POSSIBLE CAUSES:")
print("=" * 70)
print("❌ Recent data (test set) is VERY different from training data")
print("❌ Model overfitted to historical patterns that don't hold recently")
print("❌ Economic shock/structural change happened recently")
print("❌ Features don't explain recent inflation movements")
print("❌ Too few test samples (6 months) for reliable evaluation")
print("=" * 70)
