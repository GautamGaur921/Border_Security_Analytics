
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load cleaned dataset
df = pd.read_csv("dataset/border_security_cleaned.csv")

# Select input features
features = [
    "Drone_Detection_Events",
    "AI_Detection_Accuracy",
    "Response_Time_Minutes",
    "Infrastructure_Availability"
]

X = df[features]

# Target variable
y = df["Threat_Severity"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=12345,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=12345
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n--- RANDOM FOREST MODEL RESULTS ---")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Low", "Medium", "High"]
)

os.makedirs("visualizations", exist_ok=True)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Low", "Medium", "High"],
    yticklabels=["Low", "Medium", "High"]
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Severity")
plt.ylabel("Actual Severity")
plt.tight_layout()
plt.savefig("visualizations/08_confusion_matrix.png", dpi=300)
plt.close()

# Feature Importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n--- FEATURE IMPORTANCE ---")
print(importance)

plt.figure(figsize=(8, 5))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("visualizations/09_feature_importance.png", dpi=300)
plt.close()

# Save trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/threat_severity_model.pkl")

print("\nModel saved successfully!")
print("Location: models/threat_severity_model.pkl")
print("Model training completed!")
