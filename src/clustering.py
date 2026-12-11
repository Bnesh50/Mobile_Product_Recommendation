
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
CHART_DIR = os.path.join(REPORT_DIR, "charts")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

PROFILE_FILE = os.path.join(
    DATA_DIR, "product_profiles.csv"
)

SCALED_FILE = os.path.join(
    DATA_DIR, "scaled_product_features.csv"
)

CLUSTERED_FILE = os.path.join(
    DATA_DIR, "clustered_product_profiles.csv"
)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. FEATURE CONFIGURATION
# ==========================================

FEATURES = [
    "average_price_usd",
    "average_rating",
    "average_battery_rating",
    "average_camera_rating",
    "average_performance_rating",
    "average_design_rating",
    "average_display_rating",
    "positive_share",
    "neutral_share",
    "negative_share",
    "log_review_count"
]


# ==========================================
# 3. LOAD DATASETS
# ==========================================

print("\n" + "=" * 55)
print("MOBILE PRODUCT RECOMMENDATION SYSTEM")
print("PHASE 4 - K-MEANS CLUSTERING")
print("=" * 55)

profiles = pd.read_csv(PROFILE_FILE)
scaled_df = pd.read_csv(SCALED_FILE)

print("\nDatasets loaded successfully!")
print("Product Profiles:", len(profiles))
print("Scaled Features:", len(scaled_df))


# ==========================================
# 4. VALIDATE DATA
# ==========================================

required_columns = ["brand", "model"] + FEATURES

for column in required_columns:

    if column not in profiles.columns:
        raise ValueError(
            f"Missing column in product profiles: {column}"
        )

    if column not in scaled_df.columns:
        raise ValueError(
            f"Missing column in scaled features: {column}"
        )

if len(profiles) != len(scaled_df):
    raise ValueError(
        "Product profiles and scaled features have different row counts."
    )


# ==========================================
# 5. ALIGN PRODUCTS
# ==========================================

def create_product_key(df):

    return (
        df["brand"].astype(str).str.strip().str.lower()
        + " | "
        + df["model"].astype(str).str.strip().str.lower()
    )


profiles = profiles.copy()
scaled_df = scaled_df.copy()

profiles["product_key"] = create_product_key(profiles)
scaled_df["product_key"] = create_product_key(scaled_df)

if profiles["product_key"].duplicated().any():
    raise ValueError("Duplicate product profiles found.")

if scaled_df["product_key"].duplicated().any():
    raise ValueError("Duplicate scaled products found.")

scaled_df = profiles[["product_key"]].merge(
    scaled_df[["product_key"] + FEATURES],
    on="product_key",
    how="left",
    validate="one_to_one"
)

X = scaled_df[FEATURES].astype(float)

if X.isnull().any().any():
    raise ValueError("Missing values found in features.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid numerical values found.")

if len(X) < 4:
    raise ValueError("At least four products are required.")


# ==========================================
# 6. ELBOW METHOD
# ==========================================

print("\nCalculating Elbow Method...")

k_values = range(2, min(11, len(X)))
inertia_values = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    model.fit(X)

    inertia_values.append(model.inertia_)


plt.figure(figsize=(9, 6))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method - Optimal Number of Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "elbow_method.png"),
    dpi=300
)

plt.close()


# ==========================================
# 7. SILHOUETTE SCORE ANALYSIS
# ==========================================

print("\nCalculating Silhouette Scores...")

silhouette_results = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    silhouette_results.append({

        "clusters": k,
        "silhouette_score": score,
        "inertia": model.inertia_

    })


scores_df = pd.DataFrame(silhouette_results)

print("\nCLUSTER EVALUATION")
print(scores_df.to_string(index=False))

best_k = int(
    scores_df.loc[
        scores_df["silhouette_score"].idxmax(),
        "clusters"
    ]
)

print("\nBest Silhouette Score K:", best_k)


# ==========================================
# 8. TRAIN FINAL K-MEANS MODEL
# ==========================================

print("\nTraining final K-Means model...")

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=20
)

cluster_labels = kmeans.fit_predict(X)

silhouette_value = silhouette_score(
    X,
    cluster_labels
)

print("Final Model Trained!")
print("Number of Clusters:", best_k)
print("Silhouette Score:", round(silhouette_value, 4))


# ==========================================
# 9. CREATE CLUSTERED PRODUCT DATA
# ==========================================

clustered_profiles = profiles.copy()

clustered_profiles["cluster"] = cluster_labels


# ==========================================
# 10. GENERATE CLUSTER SUMMARY
# ==========================================

print("\nGenerating cluster profiles...")

cluster_summary = clustered_profiles.groupby(
    "cluster"
).agg(

    product_count=("model", "count"),

    average_price_usd=("average_price_usd", "mean"),

    average_rating=("average_rating", "mean"),

    average_battery_rating=(
        "average_battery_rating", "mean"
    ),

    average_camera_rating=(
        "average_camera_rating", "mean"
    ),

    average_performance_rating=(
        "average_performance_rating", "mean"
    ),

    average_design_rating=(
        "average_design_rating", "mean"
    ),

    average_display_rating=(
        "average_display_rating", "mean"
    ),

    positive_share=("positive_share", "mean")

).reset_index()


# ==========================================
# 11. ASSIGN CLUSTER NAMES
# ==========================================

overall_median_price = (
    clustered_profiles["average_price_usd"].median()
)

overall_median_rating = (
    clustered_profiles["average_rating"].median()
)


def classify_cluster(row):

    if row["average_price_usd"] <= overall_median_price:
        return "Budget-Oriented"

    elif row["average_rating"] >= overall_median_rating:
        return "Premium-Oriented"

    else:
        return "Mid-Range"


cluster_names = {}

for _, row in cluster_summary.iterrows():

    cluster_names[int(row["cluster"])] = (
        classify_cluster(row)
    )


clustered_profiles["cluster_name"] = (
    clustered_profiles["cluster"].map(cluster_names)
)

cluster_summary["cluster_name"] = (
    cluster_summary["cluster"].map(cluster_names)
)


# ==========================================
# 12. SAVE CLUSTERED DATASET
# ==========================================

print("\nSaving clustered product profiles...")

clustered_profiles.to_csv(
    CLUSTERED_FILE,
    index=False
)

print("Clustered profiles saved successfully!")
print("Cluster Name Column:", 
      "cluster_name" in clustered_profiles.columns)


# ==========================================
# 13. CLUSTER DISTRIBUTION CHART
# ==========================================

plt.figure(figsize=(9, 6))

sns.countplot(
    data=clustered_profiles,
    x="cluster_name",
    order=clustered_profiles[
        "cluster_name"
    ].value_counts().index
)

plt.title("Mobile Product Cluster Distribution")
plt.xlabel("Cluster")
plt.ylabel("Number of Products")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "cluster_distribution.png"),
    dpi=300
)

plt.close()


# ==========================================
# 14. PCA VISUALIZATION
# ==========================================

print("\nApplying PCA for visualization...")

pca = PCA(
    n_components=2,
    random_state=42
)

pca_result = pca.fit_transform(X)

pca_df = pd.DataFrame(
    pca_result,
    columns=["PC1", "PC2"]
)

pca_df["cluster"] = cluster_labels
pca_df["brand"] = profiles["brand"].values
pca_df["model"] = profiles["model"].values

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette="viridis",
    s=120
)

plt.title("Mobile Product Clusters - PCA Visualization")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster")
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "cluster_pca_visualization.png"),
    dpi=300
)

plt.close()


# ==========================================
# 15. SAVE CLUSTER SUMMARY
# ==========================================

SUMMARY_FILE = os.path.join(
    REPORT_DIR,
    "cluster_summary.csv"
)

cluster_summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# ==========================================
# 16. SAVE CLUSTER EVALUATION
# ==========================================

EVALUATION_FILE = os.path.join(
    REPORT_DIR,
    "cluster_evaluation.csv"
)

scores_df.to_csv(
    EVALUATION_FILE,
    index=False
)


# ==========================================
# 17. SAVE TRAINED MODELS
# ==========================================

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "kmeans_model.pkl"
)

PCA_FILE = os.path.join(
    MODEL_DIR,
    "pca_model.pkl"
)

joblib.dump(kmeans, MODEL_FILE)
joblib.dump(pca, PCA_FILE)


# ==========================================
# 18. GENERATE CLUSTER REPORT
# ==========================================

REPORT_FILE = os.path.join(
    REPORT_DIR,
    "clustering_report.txt"
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("MOBILE PRODUCT RECOMMENDATION SYSTEM\n")
    file.write("K-MEANS CLUSTERING REPORT\n")
    file.write("=" * 50 + "\n\n")

    file.write(
        f"Total Products: {len(clustered_profiles)}\n"
    )

    file.write(
        f"Optimal K: {best_k}\n"
    )

    file.write(
        f"Silhouette Score: {silhouette_value:.4f}\n\n"
    )

    file.write("CLUSTER EVALUATION\n")
    file.write(scores_df.to_string(index=False))

    file.write("\n\nCLUSTER SUMMARY\n")
    file.write(cluster_summary.to_string(index=False))

    file.write("\n\nPRODUCT CLUSTER ASSIGNMENTS\n")

    file.write(
        clustered_profiles[
            ["brand", "model", "cluster", "cluster_name"]
        ].to_string(index=False)
    )


# ==========================================
# 19. FINAL VALIDATION
# ==========================================

print("\nFINAL VALIDATION")
print("-" * 45)

print("Total Products:", len(clustered_profiles))

print(
    "Products Assigned:",
    clustered_profiles["cluster"].notna().sum()
)

print(
    "Number of Clusters:",
    clustered_profiles["cluster"].nunique()
)

print(
    "Missing Cluster Labels:",
    clustered_profiles["cluster"].isnull().sum()
)

print(
    "Missing Cluster Names:",
    clustered_profiles["cluster_name"].isnull().sum()
)

print(
    "Cluster Name Column:",
    "cluster_name" in pd.read_csv(CLUSTERED_FILE).columns
)

print("\nCLUSTER SUMMARY")
print(cluster_summary.to_string(index=False))


# ==========================================
# 20. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 55)
print("K-MEANS CLUSTERING COMPLETED!")
print("=" * 55)

print("\nGENERATED FILES:")

print("1.", CLUSTERED_FILE)
print("2.", MODEL_FILE)
print("3.", PCA_FILE)
print("4.", SUMMARY_FILE)
print("5.", EVALUATION_FILE)
print("6.", REPORT_FILE)

print("\nGENERATED CHARTS:")

print("1. elbow_method.png")
print("2. cluster_distribution.png")
print("3. cluster_pca_visualization.png")

print("\nPHASE 4 EXECUTION COMPLETED!")
