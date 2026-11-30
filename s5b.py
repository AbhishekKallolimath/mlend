import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

X, y = make_blobs(
    n_samples=300,
    centers=3,
    random_state=42
)

new_point = np.array([[0, 0]])

# Hard clustering using K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)
kmeans.fit(X)

hard_cluster = kmeans.predict(new_point)

print("Hard Clustering:")
print("Assigned Cluster:", hard_cluster[0])

# Soft clustering using Gaussian Mixture Model
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)
gmm.fit(X)

soft_probabilities = gmm.predict_proba(new_point)

print("\nSoft Clustering:")
print("Cluster Probabilities:", soft_probabilities[0])
print("Most Likely Cluster:", gmm.predict(new_point)[0])