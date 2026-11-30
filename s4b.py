import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image

# Load sample image
image = load_sample_image("china.jpg")

plt.figure(figsize=(6, 5))
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")
plt.show()

# Convert image into pixel data
pixels = image.reshape(-1, 3)

# K-Means++ clustering
k = 5
kmeans = KMeans(
    n_clusters=k,
    init="k-means++",
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(pixels)

# Replace each pixel with its cluster centre
segmented = kmeans.cluster_centers_[labels]
segmented = segmented.reshape(image.shape).astype(np.uint8)

plt.figure(figsize=(6, 5))
plt.imshow(segmented)
plt.title("K-Means++ Image Segmentation")
plt.axis("off")
plt.show()

print("Inertia:", kmeans.inertia_)