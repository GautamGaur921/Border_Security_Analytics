
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("dataset/border_security_cleaned.csv")

# Create visualization folder if it does not exist
os.makedirs("visualizations", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Histogram - Distribution of AI Detection Accuracy
plt.figure(figsize=(8, 5))
sns.histplot(df["AI_Detection_Accuracy"], bins=20, kde=True)
plt.title("Distribution of AI Detection Accuracy")
plt.xlabel("AI Detection Accuracy (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("visualizations/01_histogram.png", dpi=300)
plt.close()

# 2. ECDF - Cumulative Distribution of Response Time
plt.figure(figsize=(8, 5))
sns.ecdfplot(data=df, x="Response_Time_Minutes")
plt.title("Cumulative Distribution of Response Time")
plt.xlabel("Response Time (Minutes)")
plt.ylabel("Cumulative Probability")
plt.tight_layout()
plt.savefig("visualizations/02_ecdf.png", dpi=300)
plt.close()

# 3. Box Plot - Response Time by Threat Severity
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Threat_Severity", y="Response_Time_Minutes")
plt.title("Response Time by Threat Severity")
plt.xlabel("Threat Severity")
plt.ylabel("Response Time (Minutes)")
plt.tight_layout()
plt.savefig("visualizations/03_boxplot.png", dpi=300)
plt.close()

# 4. Violin Plot - AI Accuracy by Surveillance Technology
plt.figure(figsize=(9, 5))
sns.violinplot(
    data=df,
    x="Surveillance_Technology",
    y="AI_Detection_Accuracy"
)
plt.title("AI Detection Accuracy by Surveillance Technology")
plt.xlabel("Surveillance Technology")
plt.ylabel("AI Detection Accuracy (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("visualizations/04_violinplot.png", dpi=300)
plt.close()

# 5. Correlation Heatmap - Numerical Features
plt.figure(figsize=(9, 6))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("visualizations/05_heatmap.png", dpi=300)
plt.close()

# 6. Scatter Plot - AI Accuracy vs Response Time
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="AI_Detection_Accuracy",
    y="Response_Time_Minutes",
    hue="Threat_Severity",
    alpha=0.7
)
plt.title("AI Detection Accuracy vs Response Time")
plt.xlabel("AI Detection Accuracy (%)")
plt.ylabel("Response Time (Minutes)")
plt.tight_layout()
plt.savefig("visualizations/06_scatterplot.png", dpi=300)
plt.close()

# 7. Bar Chart - Number of Detection Events by Technology
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="Surveillance_Technology",
    y="Drone_Detection_Events",
    errorbar=None
)
plt.title("Average Detection Events by Surveillance Technology")
plt.xlabel("Surveillance Technology")
plt.ylabel("Average Detection Events")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("visualizations/07_barchart.png", dpi=300)
plt.close()

print("All visualizations generated successfully!")
print("Charts are saved in the visualizations folder.")
