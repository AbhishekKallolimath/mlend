import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score

X, y = make_blobs(
    n_samples=500,
    centers=4,
    n_features=2,
    random_state=42
)

inertias = []

for k in range(2, 10):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X)
    inertias.append(model.inertia_)

plt.plot(range(2, 10), inertias, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

k = 4

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
k_labels = kmeans.fit_predict(X)

mini = MiniBatchKMeans(
    n_clusters=k,
    random_state=42,
    batch_size=50,
    n_init=10
)
m_labels = mini.fit_predict(X)

print("K-Means Inertia:", kmeans.inertia_)
print("Mini-Batch K-Means Inertia:", mini.inertia_)

print("K-Means Silhouette:",
      silhouette_score(X, k_labels))

print("Mini-Batch Silhouette:",
      silhouette_score(X, m_labels))

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=k_labels, cmap="viridis")
plt.title("K-Means")

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=m_labels, cmap="viridis")
plt.title("Mini-Batch K-Means")

plt.show()