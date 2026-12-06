
import pandas as pd
import numpy as np
from scipy import stats

# Load dataset
df = pd.read_csv("dataset/border_security_dataset.csv")

print("Original Dataset Shape:", df.shape)

# 1. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Missing value imputation
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values handled!")

# 3. Remove duplicate records
df = df.drop_duplicates()

print("Duplicates removed!")

# 4. Z-Score outlier detection
print("\n--- Z-SCORE OUTLIER DETECTION ---")

for col in numeric_cols:
    z_scores = np.abs(stats.zscore(df[col]))
    outliers = (z_scores > 3).sum()
    print(col, "Outliers:", outliers)

# 5. Tukey IQR method
print("\n--- IQR OUTLIER DETECTION ---")

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = ((df[col] < lower) | (df[col] > upper)).sum()

    print(col, "Outliers:", outliers)

# 6. Noise smoothing using binning
df["Response_Time_Binned"] = pd.cut(
    df["Response_Time_Minutes"],
    bins=3,
    labels=["Low", "Medium", "High"]
)

print("\nNoise smoothing using binning completed!")

# 7. Correlation analysis
print("\n--- CORRELATION MATRIX ---")
print(df.select_dtypes(include=np.number).corr())

# 8. Save preprocessed dataset
df.to_csv("dataset/border_security_cleaned.csv", index=False)

print("\nPreprocessing completed!")
print("Cleaned Dataset Shape:", df.shape)
print("Cleaned dataset saved successfully!")
