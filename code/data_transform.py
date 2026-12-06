
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("dataset/border_security_cleaned.csv")

# Select numerical features
features = [
    "Drone_Detection_Events",
    "AI_Detection_Accuracy",
    "Response_Time_Minutes",
    "Infrastructure_Availability"
]

X = df[features]

# 1. Normalization using Min-Max Scaler
minmax = MinMaxScaler()
X_normalized = minmax.fit_transform(X)

print("--- NORMALIZATION ---")
print("Normalized Data (First 5 Rows):")
print(X_normalized[:5])

# 2. Standardization
standard = StandardScaler()
X_standardized = standard.fit_transform(X)

print("\n--- STANDARDIZATION ---")
print("Standardized Data (First 5 Rows):")
print(X_standardized[:5])

# 3. PCA - Dimensionality Reduction
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_standardized)

print("\n--- PCA ---")
print("Original Features:", X.shape[1])
print("Reduced Features:", X_pca.shape[1])
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

# 4. K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=12345, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_normalized)

print("\n--- K-MEANS CLUSTERING ---")
print(df["Cluster"].value_counts())

# 5. Stratified Sampling
sample, _ = train_test_split(
    df,
    test_size=0.8,
    stratify=df["Threat_Severity"],
    random_state=12345
)

print("\n--- STRATIFIED SAMPLING ---")
print("Original Records:", len(df))
print("Sample Records:", len(sample))

# 6. Save transformed dataset
df["PCA_1"] = X_pca[:, 0]
df["PCA_2"] = X_pca[:, 1]

df.to_csv("dataset/border_security_transformed.csv", index=False)

print("\nTransformation and Reduction Completed!")
print("Transformed dataset saved successfully!")
