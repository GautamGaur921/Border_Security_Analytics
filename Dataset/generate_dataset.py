
import numpy as np
import pandas as pd
import os

# Set random seed for reproducibility
np.random.seed(12413025)  # Replace with your university roll number

# Number of records
n = 1000

# Generate synthetic dataset
data = {
    "Incident_ID": range(1, n + 1),

    "Region": np.random.choice(
        ["North", "South", "East", "West"], n
    ),

    "Border_Type": np.random.choice(
        ["Land", "Coastal", "Air"], n
    ),

    "Surveillance_Technology": np.random.choice(
        ["AI_Camera", "Drone", "Radar", "Thermal_Sensor"], n
    ),

    "Drone_Detection_Events": np.random.poisson(5, n),

    "AI_Detection_Accuracy": np.random.uniform(70, 99, n).round(2),

    "Threat_Severity": np.random.choice(
        ["Low", "Medium", "High"], n
    ),

    "Response_Time_Minutes": np.random.normal(15, 5, n).round(2),

    "Infrastructure_Availability": np.random.uniform(60, 100, n).round(2),

    "Personnel_Training_Level": np.random.choice(
        ["Basic", "Intermediate", "Advanced"], n
    ),

    "Incident_Status": np.random.choice(
        ["Resolved", "Pending", "Under_Investigation"], n
    )
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# Generate threat severity using a simulated risk score
risk_score = (
    0.30 * (df["Drone_Detection_Events"] / 15) +
    0.25 * ((100 - df["AI_Detection_Accuracy"]) / 30) +
    0.25 * (df["Response_Time_Minutes"] / 30) +
    0.20 * ((100 - df["Infrastructure_Availability"]) / 40)
)

df["Threat_Severity"] = pd.qcut(
    risk_score,
    q=3,
    labels=["Low", "Medium", "High"]
)

# Save dataset
output_path = os.path.join(
    os.path.dirname(__file__), "border_security_dataset.csv"
)

df.to_csv(output_path, index=False)

# Display dataset information
print("Dataset generated successfully!")
print("Total Records:", len(df))
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset saved at:", output_path)
