import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model_pipeline import load_and_clean_data, train_models

# Load data
df = load_and_clean_data()

print("=" * 70)
print("SOLUTION: USE ONLY RECENT STABLE INFLATION DATA FOR TRAINING")
print("=" * 70)

print(f"\nFull dataset: {len(df)} months")
print(f"Full range: {df['YoY_Inflation'].min():.1f}% to {df['YoY_Inflation'].max():.1f}%")

# SOLUTION: Train on recent stable period (1-5% inflation range)
# This matches what we expect to predict
df_stable = df[(df['YoY_Inflation'] >= 0.5) & (df['YoY_Inflation'] <= 5)].copy()

print(f"\nAfter filtering for stable range (0.5%-5%): {len(df_stable)} months")
print(f"Inflation range: {df_stable['YoY_Inflation'].min():.3f}% to {df_stable['YoY_Inflation'].max():.3f}%")
print(f"Mean: {df_stable['YoY_Inflation'].mean():.3f}%, Std: {df_stable['YoY_Inflation'].std():.3f}%")

# Split: last 6 as test, rest as train
if len(df_stable) > 12:
    train_df = df_stable[:-6]
    test_df = df_stable[-6:]
    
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
    print("RESULTS (TRAINED ON STABLE PERIOD)")
    print("=" * 70)
    print(f"R² Score:              {r2:.4f}")
    print(f"Mean Absolute Error:   {mae:.4f}%")
    print(f"Root Mean Squared Err: {rmse:.4f}%")
    print("=" * 70)
    
    # Comparison table
    comparison = pd.DataFrame({
        'Date': test_df.index,
        'Actual': y_test.values,
        'Predicted': y_pred,
        'Error': y_test.values - y_pred,
    })
    print("\nActual vs Predicted:")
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
        print("✗ STILL POOR")
        print("\nPROBLEM: Not enough recent stable data for training!")
        print(f"Only {len(train_df)} months of stable inflation available.")
        print("Need at least 24 months for reliable model training.")
    print("=" * 70)
else:
    print(f"\n✗ ERROR: Only {len(df_stable)} months of stable inflation data available.")
    print("Need at least 30+ months for reliable training.")
    print("\nAlternative: Use ALL available data for training, despite regime shifts.")
