
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    REPORT_DIR,
    "recommendation_results.csv"
)

INPUT_FILES = [
    os.path.join(DATA_DIR, "clustered_product_profiles.csv"),
    os.path.join(DATA_DIR, "product_profiles.csv"),
    os.path.join(REPORT_DIR, "product_summary.csv")
]


# =====================================================
# 2. LOAD PRODUCT DATA
# =====================================================

def load_product_data():

    for file_path in INPUT_FILES:

        if os.path.exists(file_path):

            df = pd.read_csv(file_path)

            if not df.empty:
                print("Dataset loaded:", file_path)
                return df

    raise FileNotFoundError(
        "Product profiles dataset not found."
    )


# =====================================================
# 3. COLUMN DETECTION
# =====================================================

def find_column(df, candidates):

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


# =====================================================
# 4. RECOMMENDATION ENGINE
# =====================================================

def generate_recommendations(df, top_n=5):

    brand_col = find_column(
        df, ["brand"]
    )

    model_col = find_column(
        df, ["model", "product", "product_name", "mobile_name"]
    )

    if model_col is None:
        raise ValueError("Model column not found.")

    if brand_col is None:
        raise ValueError("Brand column not found.")

    price_col = find_column(
        df, ["average_price_usd", "price_usd", "price"]
    )

    rating_col = find_column(
        df, ["average_rating", "rating"]
    )

    battery_col = find_column(
        df, ["average_battery_rating", "battery_rating"]
    )

    camera_col = find_column(
        df, ["average_camera_rating", "camera_rating"]
    )

    performance_col = find_column(
        df, ["average_performance_rating", "performance_rating"]
    )

    cluster_col = find_column(
        df, ["cluster"]
    )

    cluster_name_col = find_column(
        df, ["cluster_name"]
    )

    # Select numerical features
    excluded = {
        model_col,
        brand_col,
        cluster_col
    }

    numeric_cols = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in excluded
    ]

    if len(numeric_cols) < 2:
        raise ValueError(
            "Not enough numerical features for recommendations."
        )

    # Prepare numerical data
    features = df[numeric_cols].copy()

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    features = features.fillna(
        features.median()
    )

    features = features.fillna(0)

    # Standardize features
    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(features)

    # Calculate cosine similarity
    similarity_matrix = cosine_similarity(
        scaled_features
    )

    results = []

    total_products = len(df)

    print("\nGenerating recommendations for all products...\n")

    # Generate recommendations for every product
    for i in range(total_products):

        similarities = similarity_matrix[i].copy()

        # Exclude the selected product itself
        similarities[i] = -1

        # Get top similar products
        recommended_indices = np.argsort(
            similarities
        )[::-1][:min(top_n, total_products - 1)]

        selected_model = str(df.iloc[i][model_col])

        print("Processing:", selected_model)

        for rank, j in enumerate(recommended_indices, start=1):

            selected = df.iloc[i]
            recommended = df.iloc[j]

            similarity_score = max(
                0,
                min(1, float(similarities[j]))
            )

            # Find common strong features
            feature_differences = (
                scaled_features[i] - scaled_features[j]
            )

            similar_feature_indices = np.argsort(
                np.abs(feature_differences)
            )[:3]

            similar_features = ", ".join(
                numeric_cols[k]
                for k in similar_feature_indices
            )

            results.append({

                "selected_product": selected[model_col],

                "recommended_brand": recommended[brand_col],

                "recommended_model": recommended[model_col],

                "price_usd": (
                    recommended[price_col]
                    if price_col else np.nan
                ),

                "average_rating": (
                    recommended[rating_col]
                    if rating_col else np.nan
                ),

                "battery_rating": (
                    recommended[battery_col]
                    if battery_col else np.nan
                ),

                "camera_rating": (
                    recommended[camera_col]
                    if camera_col else np.nan
                ),

                "performance_rating": (
                    recommended[performance_col]
                    if performance_col else np.nan
                ),

                "cluster": (
                    recommended[cluster_col]
                    if cluster_col else np.nan
                ),

                "cluster_name": (
                    recommended[cluster_name_col]
                    if cluster_name_col else "Unknown"
                ),

                "similarity_score": round(
                    similarity_score, 4
                ),

                "similarity_percentage": round(
                    similarity_score * 100, 2
                ),

                "similar_features": similar_features

            })

        print(
            f"Completed {selected_model}: "
            f"{len(recommended_indices)} recommendations"
        )

    return pd.DataFrame(results)


# =====================================================
# 5. SAVE RECOMMENDATION RESULTS
# =====================================================

def main():

    print("=" * 60)
    print("MOBILE PRODUCT RECOMMENDATION SYSTEM")
    print("=" * 60)

    df = load_product_data()

    print("\nTotal products:", len(df))

    recommendations = generate_recommendations(
        df,
        top_n=5
    )

    recommendations.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL VALIDATION")
    print("=" * 60)

    print(
        "Products processed:",
        df.shape[0]
    )

    print(
        "Total recommendation records:",
        len(recommendations)
    )

    print(
        "Unique selected products:",
        recommendations["selected_product"].nunique()
    )

    print(
        "Missing values:",
        recommendations.isnull().sum().sum()
    )

    print(
        "Duplicate records:",
        recommendations.duplicated().sum()
    )

    print("\nOUTPUT FILE:")
    print(OUTPUT_FILE)

    print("\nRECOMMENDATION ENGINE COMPLETED SUCCESSFULLY!")


# =====================================================
# 6. EXECUTION
# =====================================================

if __name__ == "__main__":
    main()
