import nbformat as nbf

nb = nbf.v4.new_notebook()

text_1 = """# Shopper Spectrum: Customer Segmentation and Product Recommendations"""
code_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import pickle

import warnings
warnings.filterwarnings('ignore')
"""

text_2 = """## 1. Data Collection and Understanding"""
code_2 = """# Load dataset
df = pd.read_csv('online_retail.csv', encoding='unicode_escape')
display(df.head())
display(df.info())
"""

text_3 = """## 2. Data Preprocessing"""
code_3 = """# Remove rows with missing CustomerID
df_clean = df.dropna(subset=['CustomerID'])

# Exclude cancelled invoices (InvoiceNo starting with 'C')
df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]

# Remove negative or zero quantities and prices
df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]

print(f"Data shape after cleaning: {df_clean.shape}")
"""

text_4 = """## 3. Exploratory Data Analysis (EDA)"""
code_4 = """# Analyze transaction volume by country
plt.figure(figsize=(12, 6))
df_clean['Country'].value_counts().head(10).plot(kind='bar')
plt.title('Top 10 Countries by Transaction Volume')
plt.ylabel('Number of Transactions')
plt.show()

# Identify top-selling products
plt.figure(figsize=(12, 6))
df_clean.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10).plot(kind='bar')
plt.title('Top 10 Selling Products by Quantity')
plt.ylabel('Total Quantity Sold')
plt.show()

# Monetary distribution
df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']
"""

text_5 = """## 4. Clustering Methodology (RFM Analysis)"""
code_5 = """# Feature Engineering
# Calculate Recency, Frequency, and Monetary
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

display(rfm.head())

# Standardize/Normalize the RFM values
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)
rfm_scaled = pd.DataFrame(rfm_scaled, index=rfm.index, columns=rfm.columns)

# Elbow Method
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(rfm_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker='o')
plt.title('Elbow Curve')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.show()

# Based on Elbow, we choose 4 clusters
kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Label clusters by interpreting averages
cluster_avg = rfm.groupby('Cluster').mean()
display(cluster_avg)

# Let's assign labels
def assign_label(row):
    # Determine segments based on average RFM per cluster
    monetary_means = rfm.groupby('Cluster')['Monetary'].mean()
    recency_means = rfm.groupby('Cluster')['Recency'].mean()
    freq_means = rfm.groupby('Cluster')['Frequency'].mean()
    
    high_value_cluster = monetary_means.idxmax()
    at_risk_cluster = recency_means.idxmax()
    
    # Simple heuristic
    if row['Cluster'] == high_value_cluster:
        return 'High-Value'
    elif row['Cluster'] == at_risk_cluster:
        return 'At-Risk'
    elif row['Cluster'] == freq_means.idxmin() and row['Cluster'] != at_risk_cluster:
        return 'Occasional'
    else:
        return 'Regular'

rfm['Segment'] = rfm.apply(assign_label, axis=1)
display(rfm['Segment'].value_counts())

# Save the scaler and kmeans model
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
    
with open('kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)
"""

text_6 = """## 5. Recommendation System Approach"""
code_6 = """# Compute cosine similarity between products based on purchase history
# We create a CustomerID-Description matrix

# Since the dataset is large, we can filter for top 1000 products and top 2000 customers if memory is an issue.
# But let's try the full sparse matrix.
user_item_matrix = df_clean.pivot_table(index='CustomerID', columns='Description', values='Quantity', fill_value=0)

# We want Item-based Collaborative Filtering, so we transpose
item_user_matrix = user_item_matrix.T

# Convert to sparse matrix
from scipy.sparse import csr_matrix
item_user_sparse = csr_matrix(item_user_matrix.values)

# Compute cosine similarity
similarity_matrix = cosine_similarity(item_user_sparse)

# Create a DataFrame for similarity
similarity_df = pd.DataFrame(similarity_matrix, index=item_user_matrix.index, columns=item_user_matrix.index)

# Save the similarity dataframe
similarity_df.to_pickle('similarity_matrix.pkl')

print("Model and similarity matrix saved successfully.")
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text_1),
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_markdown_cell(text_2),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_markdown_cell(text_3),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_markdown_cell(text_4),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_markdown_cell(text_5),
    nbf.v4.new_code_cell(code_5),
    nbf.v4.new_markdown_cell(text_6),
    nbf.v4.new_code_cell(code_6)
]

with open('notebook.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
