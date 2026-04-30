# models.py
import os
import warnings

# Use Agg backend so savefig works in headless environments
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Optional: for more robust encoding
from sklearn.preprocessing import LabelEncoder
import numpy as np

# ---------------------------
# Helper: ensure example data exists if CSV missing (for demo)
# ---------------------------
def load_or_create_market_data(path='Market_data.csv'):
    if os.path.exists(path):
        df = pd.read_csv(path)
        required_cols = {'price', 'demand', 'month', 'year', 'season', 'location', 'crop'}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"CSV found but missing required columns: {required_cols - set(df.columns)}")
        return df
    # create synthetic demo dataframe if no CSV available
    months = list(range(1,13))
    crops = ['Tomato','Carrot','Potato','Cabbage','Cauliflower','Beetroot']
    seasons = ['Summer','Winter','Monsoon','Post-Monsoon']
    locations = ['Karnataka','Tamil Nadu','Kerala','Andhra Pradesh','Maharashtra']

    rows = []
    for year in [2022, 2023]:
        for month in months:
            for crop in crops:
                price = max(10, np.round(20 + 5*np.sin(month/2.0) + np.random.randn()*2, 2))
                demand = max(20, np.round(70 + 10*np.cos(month/3.0) + np.random.randn()*5, 2))
                season = seasons[(month % 4)]
                location = np.random.choice(locations)
                rows.append({
                    'year': year,
                    'month': month,
                    'price': price,
                    'demand': demand,
                    'season': season,
                    'location': location,
                    'crop': crop
                })
    df = pd.DataFrame(rows)
    return df

def load_soil_data(path='soil_data.csv'):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None  # optional

# ---------------------------
# K-means clustering
# ---------------------------
def cluster_market_data(market_df, n_clusters=3):
    features = market_df[['price', 'demand']].dropna()
    # explicit n_init for sklearn compatibility
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    # attach labels back on the same index
    market_df = market_df.copy()
    # if features had dropped rows, reindex labels to those rows
    market_df.loc[features.index, 'cluster'] = labels
    grouped = market_df.groupby('cluster')[['price','demand']].mean().round(2)
    centers = kmeans.cluster_centers_
    return grouped, centers, market_df

# ---------------------------
# HTML table generator
# ---------------------------
def get_clusters_html(market_df):
    grouped, centers, _ = cluster_market_data(market_df)
    clusters_html = grouped.to_html(classes='table table-striped', index=True)
    centers_str = ', '.join([f"[{', '.join([f'{c:.2f}' for c in center])}]" for center in centers])
    return clusters_html, centers_str

# ---------------------------
# Chart generator
# ---------------------------
def generate_market_chart(market_df, out_dir='static', out_name='market_trend.png'):
    # ensure static folder exists
    os.makedirs(out_dir, exist_ok=True)
    # average price by month (handle missing month column gracefully)
    if 'month' in market_df.columns:
        trend_df = market_df.groupby('month')['price'].mean().reset_index()
    else:
        # fallback: use index as x
        trend_df = market_df.reset_index().groupby('index')['price'].mean().reset_index()
        trend_df.rename(columns={'index': 'month'}, inplace=True)

    plt.figure(figsize=(8,5))
    plt.plot(trend_df['month'], trend_df['price'], marker='o', color='green')
    plt.title('Average Price Trend Over Months')
    plt.xlabel('Month')
    plt.ylabel('Average Price')
    plt.grid(True)

    chart_path = os.path.join(out_dir, out_name)
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()
    return chart_path

# ---------------------------
# Simple crop recommendation (rules)
# ---------------------------
def recommend_crop(ph):
    ph = float(ph)
    if 5 <= ph <= 6:
        return ['Carrot', 'Beetroot']
    elif 6 < ph <= 7:
        return ['Tomato', 'Potato']
    else:
        return ['Cabbage', 'Cauliflower']

# ---------------------------
# Demand prediction (Linear Regression)
# ---------------------------
def prepare_encoders(df, cat_cols):
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        le.fit(df[col].astype(str).values)  # ensure string
        encoders[col] = le
    return encoders

def encode_with_encoders(val, encoder):
    # if val unseen, raise so caller can handle
    val_str = str(val)
    classes = list(encoder.classes_)
    if val_str not in classes:
        raise ValueError(f"Unseen category '{val}' for encoder with classes {classes}")
    return int(encoder.transform([val_str])[0])

def predict_demand(market_df, year, month, season, location, crop, price_assumption=50.0):
    df = market_df.copy()
    # ensure required columns exist
    req = ['year','month','price','demand','season','location','crop']
    if not set(req).issubset(df.columns):
        raise ValueError(f"Dataframe must contain columns: {req}")

    # prepare label encoders for season/location/crop
    cat_cols = ['season','location','crop']
    encoders = prepare_encoders(df, cat_cols)

    # build X and y
    df['season_enc'] = encoders['season'].transform(df['season'].astype(str))
    df['location_enc'] = encoders['location'].transform(df['location'].astype(str))
    df['crop_enc'] = encoders['crop'].transform(df['crop'].astype(str))

    X = df[['year','month','season_enc','location_enc','crop_enc','price']].astype(float)
    y = df['demand'].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    # map inputs to encoded values (must exist in training categories)
    try:
        season_enc = encode_with_encoders(season, encoders['season'])
        location_enc = encode_with_encoders(location, encoders['location'])
        crop_enc = encode_with_encoders(crop, encoders['crop'])
    except ValueError as e:
        # If input category unseen, return explanatory message or fallback
        raise ValueError(f"Prediction input error: {e}")

    input_row = np.array([[float(year), float(month), season_enc, location_enc, crop_enc, float(price_assumption)]])
    pred = model.predict(input_row)[0]
    return round(float(pred), 2)

# ---------------------------
# Aggregator for dashboard use
# ---------------------------
def get_dashboard_data(market_path='Market_data.csv'):
    market_df = load_or_create_market_data(market_path)
    soil_df = load_soil_data('soil_data.csv')  # optional, may be None

    clusters_html, centers_str = get_clusters_html(market_df)
    chart_path = generate_market_chart(market_df, out_dir='static', out_name='market_trend.png')
    recommendations = recommend_crop(6.5)  # example
    try:
        demand_pred = predict_demand(market_df, year=2023, month=10, season='Monsoon', location='Karnataka', crop='Carrot', price_assumption=50.0)
    except ValueError as e:
        demand_pred = str(e)

    return {
        'clusters': clusters_html,
        'centers': centers_str,
        'chart_path': chart_path,
        'recommendations': recommendations,
        'demand_prediction': demand_pred
    }

# ---------------------------
# Run quick test when executed directly
# ---------------------------
if __name__ == '__main__':
    try:
        data = get_dashboard_data()
        print("Clusters (HTML snippet):")
        print(data['clusters'][:400], '...')  # print first part
        print("Cluster centers:", data['centers'])
        print("Chart saved to:", data['chart_path'])
        print("Recommendations:", data['recommendations'])
        print("Demand prediction:", data['demand_prediction'])
    except Exception as exc:
        print("Error while running dashboard data generation:", str(exc))
        raise
