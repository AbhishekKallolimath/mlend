import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# Generate sample data
X, y = make_blobs(
    n_samples=300,
    centers=2,
    cluster_std=1.0,
    random_state=42
)

# Add some outliers
import numpy as np

rng = np.random.RandomState(42)
outliers = rng.uniform(
    low=-10,
    high=10,
    size=(20, 2)
)

X = np.vstack([X, outliers])

# Isolation Forest
iso = IsolationForest(
    contamination=0.06,
    random_state=42
)

iso_labels = iso.fit_predict(X)

# Local Outlier Factor
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.06
)

lof_labels = lof.fit_predict(X)

print("Isolation Forest Outliers:",
      np.sum(iso_labels == -1))

print("LOF Outliers:",
      np.sum(lof_labels == -1))

# Visualization
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(
    X[:, 0], X[:, 1],
    c=iso_labels,
    cmap="coolwarm"
)
plt.title("Isolation Forest")

plt.subplot(1, 2, 2)
plt.scatter(
    X[:, 0], X[:, 1],
    c=lof_labels,
    cmap="coolwarm"
)
plt.title("Local Outlier Factor")

plt.show()