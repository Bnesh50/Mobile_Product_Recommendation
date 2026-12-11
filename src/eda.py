
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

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

REPORT_DIR = os.path.join(BASE_DIR, "reports")
CHART_DIR = os.path.join(REPORT_DIR, "charts")

os.makedirs(CHART_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

print("\nLoading cleaned dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)


# ==========================================
# 3. BASIC DATA ANALYSIS
# ==========================================

print("\nDATASET INFORMATION")
print(df.info())

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nBRAND COUNT")
print(df["brand"].value_counts())

print("\nMODEL COUNT")
print(df["model"].value_counts())


# ==========================================
# 4. BRAND-WISE REVIEW ANALYSIS
# ==========================================

plt.figure(figsize=(10, 6))

brand_counts = df["brand"].value_counts()

sns.barplot(
    x=brand_counts.index,
    y=brand_counts.values
)

plt.title("Brand-wise Mobile Reviews")
plt.xlabel("Mobile Brand")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "brand_wise_reviews.png")
)

plt.close()


# ==========================================
# 5. MODEL-WISE AVERAGE RATINGS
# ==========================================

model_ratings = (
    df.groupby("model")["rating"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=model_ratings.index,
    y=model_ratings.values
)

plt.title("Model-wise Average Customer Ratings")
plt.xlabel("Mobile Model")
plt.ylabel("Average Rating")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "model_average_ratings.png")
)

plt.close()


# ==========================================
# 6. PRICE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="price_usd",
    bins=30,
    kde=True
)

plt.title("Mobile Phone Price Distribution")
plt.xlabel("Price in USD")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "price_distribution.png")
)

plt.close()


# ==========================================
# 7. CUSTOMER SENTIMENT ANALYSIS
# ==========================================

plt.figure(figsize=(8, 6))

sentiment_counts = df["sentiment"].value_counts()

plt.pie(
    sentiment_counts.values,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Customer Sentiment Distribution")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "sentiment_distribution.png")
)

plt.close()


# ==========================================
# 8. PRODUCT FEATURE RATINGS
# ==========================================

feature_columns = [
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating"
]

feature_means = df[feature_columns].mean()

plt.figure(figsize=(10, 6))

sns.barplot(
    x=feature_means.index,
    y=feature_means.values
)

plt.title("Average Mobile Feature Ratings")
plt.xlabel("Product Features")
plt.ylabel("Average Rating")

plt.xticks(rotation=25)

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "feature_ratings.png")
)

plt.close()


# ==========================================
# 9. COUNTRY-WISE REVIEW ANALYSIS
# ==========================================

country_counts = (
    df["country"]
    .value_counts()
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=country_counts.index,
    y=country_counts.values
)

plt.title("Top 10 Countries by Number of Reviews")
plt.xlabel("Country")
plt.ylabel("Number of Reviews")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "country_wise_reviews.png")
)

plt.close()


# ==========================================
# 10. RATING CORRELATION ANALYSIS
# ==========================================

correlation_columns = [
    "rating",
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating"
]

correlation_matrix = df[
    correlation_columns
].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Mobile Ratings")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "rating_correlation.png")
)

plt.close()


# ==========================================
# 11. AGE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="age",
    bins=20,
    kde=True
)

plt.title("Customer Age Distribution")
plt.xlabel("Customer Age")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "customer_age_distribution.png")
)

plt.close()


# ==========================================
# 12. VERIFIED PURCHASE ANALYSIS
# ==========================================

plt.figure(figsize=(8, 6))

purchase_counts = df["verified_purchase"].value_counts()

sns.barplot(
    x=purchase_counts.index.astype(str),
    y=purchase_counts.values
)

plt.title("Verified Purchase Distribution")
plt.xlabel("Verified Purchase")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "verified_purchase.png")
)

plt.close()


# ==========================================
# 13. BRAND-WISE FEATURE ANALYSIS
# ==========================================

brand_features = df.groupby("brand")[
    feature_columns
].mean()

plt.figure(figsize=(12, 7))

sns.heatmap(
    brand_features,
    annot=True,
    cmap="YlGnBu",
    fmt=".2f"
)

plt.title("Brand-wise Mobile Feature Ratings")
plt.xlabel("Mobile Features")
plt.ylabel("Brand")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "brand_feature_analysis.png")
)

plt.close()


# ==========================================
# 14. GENERATE BUSINESS INSIGHTS
# ==========================================

top_brand = df["brand"].value_counts().idxmax()

top_model = model_ratings.idxmax()

average_rating = df["rating"].mean()

average_price = df["price_usd"].mean()

most_common_sentiment = sentiment_counts.idxmax()

best_feature = feature_means.idxmax()

worst_feature = feature_means.idxmin()

top_country = country_counts.index[0]

insights = [
    "MOBILE PRODUCT RECOMMENDATION SYSTEM",
    "EXPLORATORY DATA ANALYSIS REPORT",
    "=" * 50,
    "",
    f"Total Reviews: {len(df)}",
    f"Number of Brands: {df['brand'].nunique()}",
    f"Number of Models: {df['model'].nunique()}",
    f"Average Customer Rating: {average_rating:.2f}",
    f"Average Mobile Price (USD): {average_price:.2f}",
    "",
    "KEY BUSINESS INSIGHTS",
    "-" * 40,
    f"Brand with Most Reviews: {top_brand}",
    f"Highest Average Rated Model: {top_model}",
    f"Most Common Sentiment: {most_common_sentiment}",
    f"Highest Rated Feature: {best_feature}",
    f"Lowest Rated Feature: {worst_feature}",
    f"Country with Most Reviews: {top_country}",
    "",
    "BRAND REVIEW DISTRIBUTION",
    "-" * 40,
    brand_counts.to_string(),
    "",
    "MODEL AVERAGE RATINGS",
    "-" * 40,
    model_ratings.to_string(),
    "",
    "FEATURE AVERAGES",
    "-" * 40,
    feature_means.to_string(),
    "",
    "SENTIMENT DISTRIBUTION",
    "-" * 40,
    sentiment_counts.to_string()
]

REPORT_FILE = os.path.join(
    REPORT_DIR,
    "eda_business_insights.txt"
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(insights))


# ==========================================
# 15. SAVE SUMMARY DATA
# ==========================================

summary = df.groupby(
    ["brand", "model"]
).agg(
    total_reviews=("rating", "count"),
    average_rating=("rating", "mean"),
    average_price_usd=("price_usd", "mean"),
    average_battery_rating=("battery_life_rating", "mean"),
    average_camera_rating=("camera_rating", "mean"),
    average_performance_rating=("performance_rating", "mean"),
    average_design_rating=("design_rating", "mean"),
    average_display_rating=("display_rating", "mean")
).reset_index()

summary.to_csv(
    os.path.join(REPORT_DIR, "product_summary.csv"),
    index=False
)


# ==========================================
# 16. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 50)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("\nTotal Reviews:", len(df))
print("Total Brands:", df["brand"].nunique())
print("Total Models:", df["model"].nunique())

print("\nTop Brand:", top_brand)
print("Top Rated Model:", top_model)
print("Average Rating:", round(average_rating, 2))
print("Average Price USD:", round(average_price, 2))

print("\nOUTPUT FILES")
print("Charts:", CHART_DIR)
print("Business Insights:", REPORT_FILE)
print("Product Summary:", os.path.join(REPORT_DIR, "product_summary.csv"))

print("\nPHASE 2 EXECUTION COMPLETED!")
