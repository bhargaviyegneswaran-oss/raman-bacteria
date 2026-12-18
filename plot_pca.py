import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

spectra = np.load("data/X_reference.npy", mmap_mode="r")
labels = np.load("data/y_reference.npy").ravel()

rng = np.random.default_rng(42)
rows = []
for isolate_id in range(5):
    matching_rows = np.flatnonzero(labels == isolate_id)
    rows.extend(rng.choice(matching_rows, size=500, replace=False))

X = spectra[rows]
y = labels[rows]

pca = PCA(n_components=2, random_state=42)
coordinates = pca.fit_transform(X)
pc1, pc2 = pca.explained_variance_ratio_

for isolate_id in range(5):
    points = coordinates[y == isolate_id]
    plt.scatter(points[:, 0], points[:, 1], s=8, alpha=0.4,
                label=f"Isolate {isolate_id}")

plt.xlabel(f"PC1 ({pc1:.1%} of variance)")
plt.ylabel(f"PC2 ({pc2:.1%} of variance)")
plt.legend()
plt.tight_layout()
plt.savefig("pca_five_isolates.png", dpi=150)