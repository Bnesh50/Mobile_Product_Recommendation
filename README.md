# Mobile Product Recommendation System

## 1. Project Overview

The Mobile Product Recommendation System is a data analytics and machine learning project designed to analyze mobile products, understand customer reviews, identify product groups, and recommend similar mobile products.

The project uses customer review data and product attributes to generate meaningful insights and personalized product recommendations.

## 2. Project Objectives

- Analyze mobile product information and customer reviews.
- Clean and preprocess raw datasets.
- Perform Exploratory Data Analysis (EDA).
- Identify important product features.
- Group similar products using K-Means clustering.
- Build a product recommendation engine.
- Develop an interactive Streamlit dashboard.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn
- Streamlit
- VS Code
- Git and GitHub

## 4. Project Modules

### Data Cleaning
Processed raw mobile review data, handled missing values, and prepared clean datasets.

### Exploratory Data Analysis
Analyzed product prices, ratings, customer sentiment, brand performance, and review distributions.

### Feature Engineering
Created product-level features such as average ratings, review counts, sentiment shares, and product attributes.

### Product Clustering
Applied K-Means clustering to group similar mobile products based on their features.

### Recommendation Engine
Developed a recommendation system that identifies similar mobile products using feature similarity.

### Interactive Dashboard
Developed a Streamlit dashboard containing five sections:

1. Overview
2. Recommendations
3. Products
4. Analytics
5. Clustering

## 5. Dashboard Features

- Business overview metrics.
- Brand and product analysis.
- Mobile product selection through dropdowns.
- Personalized product recommendations.
- Price and rating analysis.
- Customer sentiment distribution.
- Brand-wise average price comparison.
- Saved EDA visualizations.
- Product cluster distribution.
- Cluster evaluation results.

## 6. Project Folder Structure

```text
Mobile_Product_Recommendation/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│   └── charts/
│
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── clustering.py
│   └── recommendation.py
│
├── app.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project

```bash
cd Mobile_Product_Recommendation
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Dashboard

```bash
python -m streamlit run app.py
```

### Step 5: Open the Application

```text
http://localhost:8501
```

## 8. Machine Learning Algorithm

K-Means Clustering was used to group similar mobile products based on their product characteristics.

The recommendation engine uses product similarity to identify and suggest relevant alternatives.

## 9. Expected Outcome

The project provides an interactive platform for understanding mobile product performance, customer sentiment, product similarities, and personalized product recommendations.

## 10. Conclusion

This project demonstrates the practical application of data analytics, data preprocessing, machine learning, clustering, recommendation techniques, and dashboard development in the mobile product domain.