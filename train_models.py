import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('online_retail.csv', encoding='unicode_escape')

print("Preprocessing data...")
df_clean = df.dropna(subset=['CustomerID'])
df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]

print("Feature Engineering...")
df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']
df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
latest_date = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df_clean.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (latest_date - x.max()).days,
    'InvoiceNo': 'count',
    'TotalAmount': 'sum'
}).rename(columns={
    'InvoiceDate': 'Recency',
    'InvoiceNo': 'Frequency',
    'TotalAmount': 'Monetary'
})

print("Clustering...")
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Assign segment labels based on cluster centers
centers_df = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=['Recency', 'Frequency', 'Monetary'])
high_value_cluster = centers_df['Monetary'].idxmax()
at_risk_cluster = centers_df['Recency'].idxmax()
freq_min_cluster = centers_df['Frequency'].idxmin()

label_map = {}
for i in range(4):
    if i == high_value_cluster:
        label_map[i] = 'High-Value'
    elif i == at_risk_cluster:
        label_map[i] = 'At-Risk'
    elif i == freq_min_cluster and i != at_risk_cluster:
        label_map[i] = 'Occasional'
    else:
        label_map[i] = 'Regular'

rfm['Segment'] = rfm['Cluster'].map(label_map)

# Save models
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)

# Save RFM with clusters for the dashboard
rfm.to_pickle('rfm_data.pkl')

# Save summary statistics for KPI cards
summary = {
    'total_customers': int(df_clean['CustomerID'].nunique()),
    'total_transactions': int(df_clean['InvoiceNo'].nunique()),
    'total_revenue': float(df_clean['TotalAmount'].sum()),
    'total_products': int(df_clean['Description'].nunique()),
    'avg_order_value': float(df_clean.groupby('InvoiceNo')['TotalAmount'].sum().mean()),
    'top_country': df_clean['Country'].value_counts().index[0],
}
with open('summary_stats.pkl', 'wb') as f:
    pickle.dump(summary, f)

# Save cleaned data for EDA charts
eda_data = df_clean[['InvoiceNo', 'Description', 'Quantity', 'UnitPrice', 'TotalAmount', 'InvoiceDate', 'Country', 'CustomerID']].copy()
eda_data.to_pickle('eda_data.pkl')

# Save label map
with open('label_map.pkl', 'wb') as f:
    pickle.dump(label_map, f)

print("Saved clustering models and dashboard data.")

print("Building Recommendation System matrix...")
user_item_matrix = df_clean.pivot_table(index='CustomerID', columns='Description', values='Quantity', fill_value=0)
item_user_matrix = user_item_matrix.T
item_user_sparse = csr_matrix(item_user_matrix.values)

print("Computing cosine similarity...")
similarity_matrix = cosine_similarity(item_user_sparse)
similarity_df = pd.DataFrame(similarity_matrix, index=item_user_matrix.index, columns=item_user_matrix.index)
similarity_df.to_pickle('similarity_matrix.pkl')

print("All models and data saved successfully!")
