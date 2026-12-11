
import os
import pandas as pd
import streamlit as st
import plotly.express as px


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Mobile Product Recommendation System",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
CHART_DIR = os.path.join(REPORT_DIR, "charts")


# =====================================================
# 2. CUSTOM STYLING
# =====================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #1e293b !important;
    padding: 22px !important;
    border-radius: 12px !important;
    border: 1px solid #334155 !important;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: bold !important;
}

h1 {
    color: #f8fafc;
}

h2, h3 {
    color: #e2e8f0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. DATA LOADING
# =====================================================

@st.cache_data
def load_csv(path):

    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception as error:
            st.warning(
                f"Unable to read {os.path.basename(path)}: {error}"
            )

    return pd.DataFrame()


def load_first_available(paths):

    for path in paths:

        df = load_csv(path)

        if not df.empty:
            return df, path

    return pd.DataFrame(), None


product_df, product_source = load_first_available([

    os.path.join(DATA_DIR, "clustered_product_profiles.csv"),
    os.path.join(DATA_DIR, "product_profiles.csv"),
    os.path.join(REPORT_DIR, "product_summary.csv")

])

recommendation_df = load_csv(
    os.path.join(REPORT_DIR, "recommendation_results.csv")
)

cluster_df = load_csv(
    os.path.join(REPORT_DIR, "cluster_summary.csv")
)

evaluation_df = load_csv(
    os.path.join(REPORT_DIR, "cluster_evaluation.csv")
)


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def find_column(df, candidates):

    if df.empty:
        return None

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def format_number(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:,.2f}"


def normalize_product_name(value):

    return " ".join(
        str(value).strip().lower().split()
    )


def recommendation_matches(value, selected_product):

    saved_name = normalize_product_name(value)
    selected_name = normalize_product_name(selected_product)

    return (
        saved_name == selected_name
        or saved_name.endswith(" " + selected_name)
    )


def numeric_series(df, column):

    if column is None:
        return pd.Series(dtype=float)

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


# =====================================================
# 5. HEADER
# =====================================================

st.title("📱 Mobile Product Recommendation System")

st.markdown(
    "### Intelligent Product Analysis and Recommendation Dashboard"
)

st.caption(
    "Explore mobile products, customer reviews, "
    "product clusters and personalized recommendations."
)

st.divider()


# =====================================================
# 6. DATA VALIDATION
# =====================================================

if product_df.empty:

    st.error(
        "Product dataset not found. "
        "Please run the previous project phases first."
    )

    st.code("""
data/processed/clustered_product_profiles.csv
data/processed/product_profiles.csv
reports/product_summary.csv
    """)

    st.stop()


brand_col = find_column(product_df, ["brand"])

model_col = find_column(
    product_df,
    ["model", "product", "product_name", "mobile_name"]
)

price_col = find_column(
    product_df,
    ["average_price_usd", "price_usd", "price"]
)

rating_col = find_column(
    product_df,
    ["average_rating", "rating", "display_rating"]
)

cluster_col = find_column(
    product_df,
    ["cluster_name", "cluster"]
)

review_col = find_column(
    product_df,
    ["total_reviews", "review_count", "log_review_count", "count"]
)

positive_col = find_column(product_df, ["positive_share"])
neutral_col = find_column(product_df, ["neutral_share"])
negative_col = find_column(product_df, ["negative_share"])


# =====================================================
# 7. SIDEBAR FILTERS
# =====================================================

st.sidebar.title("🔍 Dashboard Filters")

filtered_df = product_df.copy()

if brand_col:

    brands = sorted(
        filtered_df[brand_col]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_brands = st.sidebar.multiselect(
        "Select Brand",
        brands,
        default=brands
    )

    filtered_df = filtered_df[
        filtered_df[brand_col].astype(str).isin(selected_brands)
    ]


if price_col:

    prices = numeric_series(
        filtered_df,
        price_col
    ).dropna()

    if not prices.empty:

        min_price = float(prices.min())
        max_price = float(prices.max())

        if min_price < max_price:

            selected_price = st.sidebar.slider(
                "Price Range (USD)",
                min_value=min_price,
                max_value=max_price,
                value=(min_price, max_price)
            )

            filtered_df = filtered_df[
                numeric_series(
                    filtered_df,
                    price_col
                ).between(
                    selected_price[0],
                    selected_price[1]
                )
            ]


# =====================================================
# 8. BUSINESS OVERVIEW
# =====================================================

st.subheader("📊 Business Overview")

c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Total Products",
        f"{len(filtered_df):,}"
    )

with c2:

    total_brands = (
        filtered_df[brand_col].nunique()
        if brand_col else 0
    )

    st.metric("Total Brands", total_brands)

with c3:

    average_rating = (
        numeric_series(filtered_df, rating_col).mean()
        if rating_col else None
    )

    st.metric(
        "Average Rating",
        format_number(average_rating)
    )

with c4:

    average_price = (
        numeric_series(filtered_df, price_col).mean()
        if price_col else None
    )

    st.metric(
        "Average Price (USD)",
        format_number(average_price)
    )


st.divider()


# =====================================================
# 9. DASHBOARD TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "🏠 Overview",
    "⭐ Recommendations",
    "📱 Products",
    "📈 Analytics",
    "🧩 Clustering"

])


# =====================================================
# TAB 1 - OVERVIEW
# =====================================================

with tab1:

    st.subheader("Product Market Overview")

    left, right = st.columns(2)

    with left:

        if brand_col:

            brand_counts = (
                filtered_df[brand_col]
                .value_counts()
                .reset_index()
            )

            brand_counts.columns = ["Brand", "Products"]

            fig = px.bar(
                brand_counts,
                x="Brand",
                y="Products",
                title="Products by Brand",
                color="Brand",
                template="plotly_dark"
            )

            fig.update_layout(height=350)

            st.plotly_chart(
                fig,
                width="stretch"
            )

    with right:

        if rating_col:

            rating_values = numeric_series(
                filtered_df,
                rating_col
            ).dropna()

            if not rating_values.empty:

                fig = px.histogram(
                    x=rating_values,
                    nbins=15,
                    title="Product Rating Distribution",
                    labels={
                        "x": "Average Rating",
                        "count": "Number of Products"
                    },
                    template="plotly_dark"
                )

                fig.update_layout(height=350)

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

    st.subheader("Product Dataset Preview")

    st.dataframe(
        filtered_df.head(10),
        width="stretch",
        hide_index=True
    )


# =====================================================
# TAB 2 - RECOMMENDATIONS
# =====================================================

with tab2:

    st.subheader("⭐ Product Recommendation Engine")

    st.write(
        "Select a mobile product to explore its "
        "personalized recommendation results."
    )

    if model_col:

        available_models = sorted(
            filtered_df[model_col]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if available_models:

            selected_product = st.selectbox(
                "Choose a Mobile Product",
                available_models
            )

            st.markdown(
                f"### Selected Product: {selected_product}"
            )

            if not recommendation_df.empty:

                selected_col = find_column(
                    recommendation_df,
                    [
                        "selected_product",
                        "input_product",
                        "source_product",
                        "original_product",
                        "target_product"
                    ]
                )

                recommended_col = find_column(
                    recommendation_df,
                    [
                        "recommended_product",
                        "recommended_model",
                        "recommendation",
                        "product_name",
                        "model"
                    ]
                )

                result_df = recommendation_df.copy()

                if selected_col:

                    result_df = result_df[
                        result_df[selected_col].apply(
                            lambda value: recommendation_matches(
                                value,
                                selected_product
                            )
                        )
                    ]

                else:

                    result_df = pd.DataFrame()

                if not result_df.empty:

                    st.success(
                        f"Successfully found {len(result_df)} "
                        "recommendation(s)!"
                    )

                    st.subheader("Recommended Products")

                    st.dataframe(
                        result_df,
                        width="stretch",
                        hide_index=True
                    )

                    if recommended_col:

                        st.markdown("### Recommendation Results")

                        for number, (_, row) in enumerate(
                            result_df.iterrows(),
                            start=1
                        ):

                            st.write(
                                f"**{number}. {row[recommended_col]}**"
                            )

                else:

                    st.warning(
                        "No recommendations found for this product. "
                        "Please check the selected product name "
                        "and recommendation dataset."
                    )

            else:

                st.warning(
                    "Recommendation results file not found. "
                    "Run src/recommendation.py first."
                )

        else:

            st.warning("No products available for selection.")

    else:

        st.warning("Product model column not found.")

    st.divider()

    st.subheader("Recommendation Dataset")

    if not recommendation_df.empty:

        st.dataframe(
            recommendation_df,
            width="stretch",
            hide_index=True
        )

    else:

        st.info("No recommendation results available yet.")


# =====================================================
# TAB 3 - PRODUCTS
# =====================================================

with tab3:

    st.subheader("📱 Mobile Product Explorer")

    if model_col:

        available_models = sorted(
            filtered_df[model_col]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_model = st.selectbox(
            "Select Mobile Model",
            ["All Models"] + available_models
        )

        display_df = filtered_df.copy()

        if selected_model != "All Models":

            display_df = display_df[
                display_df[model_col].astype(str) == selected_model
            ]

        st.write(f"Products Found: {len(display_df)}")

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )

    else:

        st.warning("Product model column is not available.")


# =====================================================
# TAB 4 - ANALYTICS
# =====================================================

with tab4:

    st.subheader("📈 Product Analytics")

    col1, col2 = st.columns(2)

    with col1:

        if price_col and rating_col:

            chart_df = filtered_df[
                [price_col, rating_col]
            ].copy()

            chart_df[price_col] = pd.to_numeric(
                chart_df[price_col],
                errors="coerce"
            )

            chart_df[rating_col] = pd.to_numeric(
                chart_df[rating_col],
                errors="coerce"
            )

            chart_df = chart_df.dropna()

            if not chart_df.empty:

                fig = px.scatter(
                    chart_df,
                    x=price_col,
                    y=rating_col,
                    title="Price vs Average Rating",
                    labels={
                        price_col: "Price (USD)",
                        rating_col: "Average Rating"
                    },
                    template="plotly_dark"
                )

                fig.update_layout(height=320)

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

    with col2:

        sentiment_columns = [
            positive_col,
            neutral_col,
            negative_col
        ]

        if all(sentiment_columns):

            sentiment_df = pd.DataFrame({

                "Sentiment": [
                    "Positive",
                    "Neutral",
                    "Negative"
                ],

                "Share": [
                    numeric_series(filtered_df, positive_col).mean(),
                    numeric_series(filtered_df, neutral_col).mean(),
                    numeric_series(filtered_df, negative_col).mean()
                ]

            })

            sentiment_df = sentiment_df.dropna()

            if not sentiment_df.empty:

                fig = px.pie(
                    sentiment_df,
                    names="Sentiment",
                    values="Share",
                    title="Average Customer Sentiment Distribution",
                    hole=0.4,
                    template="plotly_dark"
                )

                fig.update_layout(height=320)

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

        else:

            st.info(
                "Sentiment columns are not available "
                "in the product dataset."
            )

    if brand_col and price_col:

        st.subheader("Brand-wise Average Price")

        price_data = filtered_df.copy()

        price_data[price_col] = pd.to_numeric(
            price_data[price_col],
            errors="coerce"
        )

        brand_price = (
            price_data.groupby(brand_col)[price_col]
            .mean()
            .reset_index()
            .dropna()
        )

        if not brand_price.empty:

            fig = px.bar(
                brand_price,
                x=brand_col,
                y=price_col,
                title="Average Price by Brand",
                color=brand_col,
                template="plotly_dark"
            )

            fig.update_layout(height=320)

            st.plotly_chart(
                fig,
                width="stretch"
            )

    st.subheader("Saved EDA Charts")

    chart_files = []

    if os.path.exists(CHART_DIR):

        chart_files = sorted([
            file for file in os.listdir(CHART_DIR)
            if file.lower().endswith(".png")
        ])

    if chart_files:

        selected_chart = st.selectbox(
            "Select an EDA Chart",
            chart_files
        )

        chart_path = os.path.join(
            CHART_DIR,
            selected_chart
        )

        left, center, right = st.columns([1, 3, 1])

        with center:

            st.image(
                chart_path,
                caption=selected_chart,
                width=550
            )

    else:

        st.info("No saved EDA charts found.")


# =====================================================
# TAB 5 - CLUSTERING
# =====================================================

with tab5:

    st.subheader("🧩 K-Means Product Clustering")

    if cluster_col:

        cluster_counts = (
            filtered_df[cluster_col]
            .fillna("Unknown")
            .astype(str)
            .value_counts()
            .reset_index()
        )

        cluster_counts.columns = [
            "Cluster",
            "Products"
        ]

        fig = px.bar(
            cluster_counts,
            x="Cluster",
            y="Products",
            color="Cluster",
            title="Product Cluster Distribution",
            template="plotly_dark"
        )

        fig.update_layout(height=350)

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.subheader("Clustered Product Profiles")

        st.dataframe(
            filtered_df,
            width="stretch",
            hide_index=True
        )

    else:

        st.warning(
            "Cluster information is not available. "
            "Run the clustering phase first."
        )

    if not cluster_df.empty:

        st.subheader("Cluster Summary")

        st.dataframe(
            cluster_df,
            width="stretch",
            hide_index=True
        )

    if not evaluation_df.empty:

        st.subheader("Cluster Evaluation")

        st.dataframe(
            evaluation_df,
            width="stretch",
            hide_index=True
        )
