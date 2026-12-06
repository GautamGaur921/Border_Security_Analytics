
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/border_security_dataset.csv")

# 1. Display first five records
print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

# 2. Dataset shape
print("\n--- DATASET SHAPE ---")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 3. Dataset information
print("\n--- DATASET INFORMATION ---")
df.info()

# 4. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# 5. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 6. Duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 7. Threat severity distribution
print("\n--- THREAT SEVERITY ---")
print(df["Threat_Severity"].value_counts())

# 8. Technology distribution
print("\n--- SURVEILLANCE TECHNOLOGY ---")
print(df["Surveillance_Technology"].value_counts())

# 9. Average response time
print("\n--- AVERAGE RESPONSE TIME ---")
print(df["Response_Time_Minutes"].mean())

print("\nData Exploration Completed!")
