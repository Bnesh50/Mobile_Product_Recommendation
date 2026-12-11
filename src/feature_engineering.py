
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "mobile_reviews_cleaned.csv"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "models"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "reports"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

print("\n" + "=" * 55)
print("MOBILE PRODUCT RECOMMENDATION SYSTEM")
print("PHASE 3 - FEATURE ENGINEERING")
print("=" * 55)

df = pd.read_csv(DATA_FILE)

print("\nDataset loaded successfully!")
print("Total Reviews:", len(df))


# ==========================================
# 3. VALIDATE REQUIRED COLUMNS
# ==========================================

required_columns = [
    "brand",
    "model",
    "price_usd",
    "rating",
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating",
    "sentiment"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

if df[["brand", "model"]].isnull().any().any():
    raise ValueError(
        "Brand or model contains missing values. "
        "Please investigate before product aggregation."
    )


# ==========================================
# 4. CLEAN SENTIMENT LABELS
# ==========================================

df["sentiment"] = (
    df["sentiment"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Normalize common sentiment labels

sentiment_mapping = {
    "positive": "positive",
    "neutral": "neutral",
    "negative": "negative"
}

df["sentiment"] = df["sentiment"].map(
    sentiment_mapping
).fillna("other")


# ==========================================
# 5. CREATE PRODUCT-LEVEL PROFILES
# ==========================================

print("\nCreating product-level profiles...")

product_profiles = df.groupby(
    ["brand", "model"]
).agg(

    total_reviews=("rating", "count"),

    average_price_usd=("price_usd", "mean"),

    average_rating=("rating", "mean"),

    average_battery_rating=(
        "battery_life_rating", "mean"
    ),

    average_camera_rating=(
        "camera_rating", "mean"
    ),

    average_performance_rating=(
        "performance_rating", "mean"
    ),

    average_design_rating=(
        "design_rating", "mean"
    ),

    average_display_rating=(
        "display_rating", "mean"
    )

).reset_index()


# ==========================================
# 6. CALCULATE SENTIMENT PERCENTAGES
# ==========================================

print("Calculating sentiment percentages...")

sentiment_shares = (
    df.assign(
        positive=(df["sentiment"] == "positive").astype(int),
        neutral=(df["sentiment"] == "neutral").astype(int),
        negative=(df["sentiment"] == "negative").astype(int)
    )
    .groupby(["brand", "model"])[
        ["positive", "neutral", "negative"]
    ]
    .mean()
    .reset_index()
)

sentiment_shares = sentiment_shares.rename(
    columns={
        "positive": "positive_share",
        "neutral": "neutral_share",
        "negative": "negative_share"
    }
)

product_profiles = product_profiles.merge(
    sentiment_shares,
    on=["brand", "model"],
    how="left"
)


# ==========================================
# 7. HANDLE PRODUCT-LEVEL MISSING VALUES
# ==========================================

print("\nChecking product-level missing values...")

numeric_columns = product_profiles.select_dtypes(
    include=np.number
).columns

for column in numeric_columns:

    product_profiles[column] = (
        product_profiles[column].fillna(
            product_profiles[column].median()
        )
    )


# ==========================================
# 8. FEATURE ENGINEERING
# ==========================================

print("\nCreating additional features...")

# Log transformation reduces the effect of
# large differences in review counts.

product_profiles["log_review_count"] = np.log1p(
    product_profiles["total_reviews"]
)


# ==========================================
# 9. SELECT MACHINE LEARNING FEATURES
# ==========================================

feature_columns = [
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

X = product_profiles[feature_columns].copy()

if X.isnull().any().any():
    raise ValueError(
        "Missing values found in machine learning features."
    )

if not np.isfinite(X.to_numpy()).all():
    raise ValueError(
        "Invalid infinite values found in ML features."
    )


# ==========================================
# 10. FEATURE SCALING
# ==========================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

scaled_features = scaler.fit_transform(X)

scaled_df = pd.DataFrame(
    scaled_features,
    columns=feature_columns
)

scaled_df.insert(
    0,
    "model",
    product_profiles["model"].values
)

scaled_df.insert(
    0,
    "brand",
    product_profiles["brand"].values
)


# ==========================================
# 11. SAVE PRODUCT PROFILES
# ==========================================

PROFILE_FILE = os.path.join(
    PROCESSED_DIR,
    "product_profiles.csv"
)

product_profiles.to_csv(
    PROFILE_FILE,
    index=False
)


# ==========================================
# 12. SAVE SCALED FEATURES
# ==========================================

SCALED_FILE = os.path.join(
    PROCESSED_DIR,
    "scaled_product_features.csv"
)

scaled_df.to_csv(
    SCALED_FILE,
    index=False
)


# ==========================================
# 13. SAVE SCALER MODEL
# ==========================================

SCALER_FILE = os.path.join(
    MODEL_DIR,
    "standard_scaler.pkl"
)

joblib.dump(
    scaler,
    SCALER_FILE
)


# ==========================================
# 14. SAVE FEATURE INFORMATION
# ==========================================

FEATURE_FILE = os.path.join(
    REPORT_DIR,
    "selected_features.txt"
)

with open(
    FEATURE_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("SELECTED MACHINE LEARNING FEATURES\n")
    file.write("=" * 45 + "\n\n")

    for feature in feature_columns:
        file.write(feature + "\n")

    file.write(
        f"\nTotal Features: {len(feature_columns)}\n"
    )

    file.write(
        f"Total Product Profiles: {len(product_profiles)}\n"
    )


# ==========================================
# 15. FINAL VALIDATION
# ==========================================

print("\nFINAL VALIDATION")
print("-" * 45)

print("Original Reviews:", len(df))

print(
    "Product Profiles:",
    len(product_profiles)
)

print(
    "Selected Features:",
    len(feature_columns)
)

print(
    "Missing Values:",
    product_profiles.isnull().sum().sum()
)

print(
    "Duplicate Product Profiles:",
    product_profiles.duplicated(
        subset=["brand", "model"]
    ).sum()
)


# ==========================================
# 16. DISPLAY PRODUCT PROFILES
# ==========================================

print("\nPRODUCT PROFILE PREVIEW")

print(
    product_profiles.head().to_string(index=False)
)

print("\nSCALED FEATURES PREVIEW")

print(
    scaled_df.head().to_string(index=False)
)


# ==========================================
# 17. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 55)
print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nGENERATED FILES:")

print("1.", PROFILE_FILE)
print("2.", SCALED_FILE)
print("3.", SCALER_FILE)
print("4.", FEATURE_FILE)

print("\nPHASE 3 EXECUTION COMPLETED!")
