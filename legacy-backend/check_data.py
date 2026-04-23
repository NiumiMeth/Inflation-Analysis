import pandas as pd

# Load Book3 properly
df = pd.read_excel('Book3.xlsx', sheet_name='CCPI_Dataset', header=2)
print("Raw first row (headers):")
print(df.iloc[0].tolist()[:15])

df.columns = df.iloc[0]
df = df.iloc[1:].reset_index(drop=True)

print("\n\nActual columns with YoY/Inflation:")
print([c for c in df.columns if 'YoY' in str(c) or 'Inflation' in str(c)])

print("\n\nData sample with all potential inflation columns:")
yoy_cols = [c for c in df.columns if 'YoY' in str(c) or 'Inflation' in str(c)]
for col in yoy_cols:
    print(f"\n{col}:")
    df[col] = pd.to_numeric(df[col], errors='coerce')
    print("Last 10 values:", df[col].tail(10).values)
    print("Range:", df[col].min(), "to", df[col].max())
    print("Sample (non-null):", df[col].dropna().head(5).values)
