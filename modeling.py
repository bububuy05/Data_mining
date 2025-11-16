# ===========================================
# 1. IMPORT LIBRARIES
# ===========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ===========================================
# 2. LOAD DATA
# ===========================================
df = pd.read_csv("marketing_campaign.csv", sep="\t")

# ===========================================
# 3. DATA CLEANING
# ===========================================

# Hapus baris dengan nilai income kosong
df = df.dropna(subset=["Income"])

# Hapus kolom tidak berguna
df = df.drop(columns=["Z_CostContact", "Z_Revenue"])

# Ubah Dt_Customer ke datetime
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True, errors="coerce")

# ===========================================
# 4. FEATURE SELECTION
# ===========================================
features = [
    "Income",
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
    "NumWebPurchases", "NumCatalogPurchases",
    "NumStorePurchases", "NumWebVisitsMonth",
    "Recency"
]

X = df[features]

# ===========================================
# 5. NORMALISASI
# ===========================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===========================================
# 6. ELBOW METHOD
# ===========================================
wcss = []
K = range(1, 10)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(K, wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("WCSS")
plt.show()

# ===========================================
# 7. SILHOUETTE SCORE
# ===========================================
sil_scores = []
K2 = range(2, 10)

for k in K2:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    sil_scores.append(sil)

plt.figure(figsize=(7, 4))
plt.plot(K2, sil_scores, marker="o", color="green")
plt.title("Silhouette Score per K")
plt.xlabel("K")
plt.ylabel("Silhouette Score")
plt.show()

# ===========================================
# 8. K-MEANS MODEL (K = 3)
# ===========================================
kmeans = KMeans(n_clusters=3, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# ===========================================
# 9. PCA (VISUALISASI)
# ===========================================
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

df["PCA1"] = pca_result[:, 0]
df["PCA2"] = pca_result[:, 1]

plt.figure(figsize=(7, 5))
sns.scatterplot(x="PCA1", y="PCA2", hue="Cluster", palette="viridis", data=df)
plt.title("Visualisasi Cluster PCA 2D")
plt.show()

# ===========================================
# 10. RATA-RATA PER CLUSTER
# ===========================================
cluster_summary = df.groupby("Cluster")[features].mean()
print("Rata-rata nilai setiap fitur per cluster:")
print(cluster_summary)

# ===========================================
# 11. SIMPAN HASIL CLUSTER
# ===========================================
df.to_csv("CustomerClusters.csv", index=False)
print("File hasil cluster disimpan sebagai CustomerClusters.csv")
