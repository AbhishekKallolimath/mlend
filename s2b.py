import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

X, y = make_moons(
    n_samples=500,
    noise=0.08,
    random_state=42
)

X = StandardScaler().fit_transform(X)

dbscan = DBSCAN(eps=0.25, min_samples=5)
labels = dbscan.fit_predict(X)

core_indices = dbscan.core_sample_indices_
core_mask = [i in core_indices for i in range(len(X))]

noise_mask = labels == -1
border_mask = (~noise_mask) & (~core_mask)

print("Number of clusters:",
      len(set(labels)) - (1 if -1 in labels else 0))
print("Core points:", sum(core_mask))
print("Border points:", sum(border_mask))
print("Noise points:", sum(noise_mask))

plt.figure(figsize=(8, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()