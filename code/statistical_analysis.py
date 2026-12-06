
import pandas as pd
from scipy.stats import pearsonr, chi2_contingency, f_oneway

# Load cleaned dataset
df = pd.read_csv("dataset/border_security_cleaned.csv")

# 1. Pearson Correlation
print("\n--- PEARSON CORRELATION ---")

r, p = pearsonr(
    df["AI_Detection_Accuracy"],
    df["Response_Time_Minutes"]
)

print("Correlation Coefficient:", round(r, 4))
print("P-value:", round(p, 4))

if p < 0.05:
    print("Significant relationship found.")
else:
    print("No statistically significant relationship found.")

# 2. Chi-Square Test
print("\n--- CHI-SQUARE TEST ---")

table = pd.crosstab(
    df["Threat_Severity"],
    df["Surveillance_Technology"]
)

chi2, p, dof, expected = chi2_contingency(table)

print("Chi-Square Value:", round(chi2, 4))
print("P-value:", round(p, 4))
print("Degrees of Freedom:", dof)

if p < 0.05:
    print("Significant association found.")
else:
    print("No significant association found.")

# 3. One-Way ANOVA
print("\n--- ONE-WAY ANOVA ---")

low = df[df["Threat_Severity"] == "Low"]["Response_Time_Minutes"]
medium = df[df["Threat_Severity"] == "Medium"]["Response_Time_Minutes"]
high = df[df["Threat_Severity"] == "High"]["Response_Time_Minutes"]

f_stat, p = f_oneway(low, medium, high)

print("F-Statistic:", round(f_stat, 4))
print("P-value:", round(p, 4))

if p < 0.05:
    print("Significant difference between group means.")
else:
    print("No statistically significant difference between group means.")

print("\nStatistical Analysis Completed!")
