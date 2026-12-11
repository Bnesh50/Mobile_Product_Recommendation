
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FILE = os.path.join(
    BASE_DIR, "data", "raw",
    "Mobile Reviews Sentiment null.csv"
)

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading Mobile Reviews Dataset...")

df = pd.read_csv(RAW_FILE)

original_rows = len(df)
original_columns = len(df.columns)

print("Original Dataset Shape:", df.shape)


# ==========================================
# 3. REMOVE DUPLICATES
# ==========================================

duplicate_count = df.duplicated().sum()
df = df.drop_duplicates().copy()

print("Duplicates Removed:", duplicate_count)


# ==========================================
# 4. CLEAN COLUMN NAMES
# ==========================================

df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)


# ==========================================
# 5. CLEAN TEXT COLUMNS
# ==========================================

text_columns = df.select_dtypes(
    include=["object", "string"]
).columns

for column in text_columns:
    df[column] = df[column].astype("string").str.strip()
    df[column] = df[column].replace(
        ["", "nan", "None", "null"], pd.NA
    )


# ==========================================
# 6. CLEAN LOCAL CURRENCY PRICES
# ==========================================

# Remove currency symbols and commas before conversion

if "price_local" in df.columns:

    df["price_local"] = (
        df["price_local"]
        .astype("string")
        .str.replace(",", "", regex=False)
        .str.replace(r"[^\d.\-]", "", regex=True)
    )

    df["price_local"] = pd.to_numeric(
        df["price_local"],
        errors="coerce"
    )


# ==========================================
# 7. CONVERT NUMERIC COLUMNS
# ==========================================

numeric_columns = [
    "age",
    "price_usd",
    "exchange_rate_to_usd",
    "rating",
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating",
    "helpful_votes"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )


# ==========================================
# 8. CONVERT DATE COLUMN
# ==========================================

if "review_date" in df.columns:
    df["review_date"] = pd.to_datetime(
        df["review_date"],
        format="mixed",
        errors="coerce"
    )


# ==========================================
# 9. HANDLE INVALID VALUES
# ==========================================

rating_columns = [
    "rating",
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating"
]

for column in rating_columns:
    if column in df.columns:
        df.loc[
            ~df[column].between(1, 5),
            column
        ] = np.nan

for column in ["price_usd", "price_local"]:
    if column in df.columns:
        df.loc[df[column] <= 0, column] = np.nan

if "age" in df.columns:
    df.loc[
        ~df["age"].between(1, 100),
        "age"
    ] = np.nan

if "helpful_votes" in df.columns:
    df.loc[df["helpful_votes"] < 0, "helpful_votes"] = np.nan


# ==========================================
# 10. HANDLE MISSING PRICES
# ==========================================

for column in ["price_usd", "price_local"]:

    if column not in df.columns:
        continue

    if "model" in df.columns:
        df[column] = df.groupby("model")[
            column
        ].transform(
            lambda x: x.fillna(x.median())
        )

    if column == "price_local" and "currency" in df.columns:
        df[column] = df.groupby("currency")[
            column
        ].transform(
            lambda x: x.fillna(x.median())
        )

    df[column] = df[column].fillna(
        df[column].median()
    )


# ==========================================
# 11. HANDLE MISSING RATINGS
# ==========================================

for column in rating_columns:

    if column not in df.columns:
        continue

    if "model" in df.columns:
        df[column] = df.groupby("model")[
            column
        ].transform(
            lambda x: x.fillna(x.median())
        )

    df[column] = df[column].fillna(
        df[column].median()
    )


# ==========================================
# 12. HANDLE MISSING AGE
# ==========================================

if "age" in df.columns:
    df["age"] = df["age"].fillna(df["age"].median())


# ==========================================
# 13. HANDLE HELPFUL VOTES
# ==========================================

if "helpful_votes" in df.columns:
    df["helpful_votes"] = df["helpful_votes"].fillna(0)


# ==========================================
# 14. HANDLE MISSING SENTIMENT
# ==========================================

def classify_sentiment(rating):

    if rating >= 4:
        return "Positive"
    elif rating <= 2:
        return "Negative"
    else:
        return "Neutral"


if "sentiment" in df.columns and "rating" in df.columns:

    missing = df["sentiment"].isna()

    df.loc[missing, "sentiment"] = (
        df.loc[missing, "rating"]
        .apply(classify_sentiment)
    )


# ==========================================
# 15. HANDLE CATEGORICAL MISSING VALUES
# ==========================================

categorical_columns = df.select_dtypes(
    include=["object", "string"]
).columns

for column in categorical_columns:
    df[column] = df[column].fillna("Unknown")


# ==========================================
# 16. FINAL DATA VALIDATION
# ==========================================

missing_values = df.isnull().sum()
remaining_missing = missing_values.sum()

remaining_duplicates = df.duplicated().sum()

print("\nFINAL DATA VALIDATION")
print("-" * 40)

print("Final Shape:", df.shape)
print("Remaining Missing Values:", remaining_missing)
print("Remaining Duplicates:", remaining_duplicates)

print("\nMissing Values by Column:")
print(missing_values[missing_values > 0])


# ==========================================
# 17. SAVE CLEANED DATASET
# ==========================================

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "mobile_reviews_cleaned.csv"
)

df.to_csv(OUTPUT_FILE, index=False)


# ==========================================
# 18. GENERATE QUALITY REPORT
# ==========================================

REPORT_FILE = os.path.join(
    REPORT_DIR,
    "data_quality_report.txt"
)

with open(REPORT_FILE, "w", encoding="utf-8") as file:

    file.write("MOBILE PRODUCT RECOMMENDATION SYSTEM\n")
    file.write("DATA QUALITY REPORT\n")
    file.write("=" * 45 + "\n\n")

    file.write(f"Original Records: {original_rows}\n")
    file.write(f"Final Records: {len(df)}\n")
    file.write(f"Original Columns: {original_columns}\n")
    file.write(f"Final Columns: {len(df.columns)}\n")
    file.write(f"Duplicates Removed: {duplicate_count}\n")
    file.write(f"Remaining Duplicates: {remaining_duplicates}\n")
    file.write(f"Remaining Missing Values: {remaining_missing}\n")

    file.write("\nMISSING VALUES BY COLUMN\n")
    file.write(missing_values.to_string())

    file.write("\n\nDATA TYPES\n")
    file.write(df.dtypes.to_string())

    if "brand" in df.columns:
        file.write("\n\nBRAND DISTRIBUTION\n")
        file.write(df["brand"].value_counts().to_string())

    if "model" in df.columns:
        file.write("\n\nMODEL DISTRIBUTION\n")
        file.write(df["model"].value_counts().to_string())


# ==========================================
# 19. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 45)
print("DATA CLEANING COMPLETED!")
print("=" * 45)

print("Original Records:", original_rows)
print("Final Records:", len(df))
print("Remaining Missing Values:", remaining_missing)
print("Remaining Duplicates:", remaining_duplicates)

print("\nCleaned CSV:", OUTPUT_FILE)
print("Quality Report:", REPORT_FILE)

print("\nDataset Preview:")
print(df.head())

print("\nPHASE 1 EXECUTION COMPLETED!")
