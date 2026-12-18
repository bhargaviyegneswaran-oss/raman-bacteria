from sklearn.ensemble import RandomForestClassifier

from scipy.signal import savgol_filter
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import normalize

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

reference = np.load("data/X_reference.npy", mmap_mode="r")
reference_labels = np.load("data/y_reference.npy").ravel().astype(int)

rng = np.random.default_rng(42)
rows = []
for isolate_id in range(5):
    matching_rows = np.flatnonzero(reference_labels == isolate_id)
    rows.extend(rng.choice(matching_rows, size=500, replace=False))

X_train = reference[rows]
y_train = reference_labels[rows]

validation = np.load("data/X_finetune.npy")
validation_labels = np.load("data/y_finetune.npy").ravel().astype(int)
keep = np.isin(validation_labels, np.arange(5))
X_val = validation[keep]
y_val = validation_labels[keep]

model = make_pipeline(
    PCA(n_components=20, random_state=42),
    LogisticRegression(max_iter=1000),
)
model.fit(X_train, y_train)
predictions = model.predict(X_val)

print(f"Training: {len(y_train)} spectra | Validation: {len(y_val)} spectra")
print(classification_report(y_val, predictions, digits=3, zero_division=0))

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(
    y_val, predictions, labels=range(5), cmap="Blues", values_format="d"
)
plt.title("Baseline predictions on validation spectra")
plt.tight_layout()
plt.savefig("baseline_confusion.png", dpi=150)

X_train_smooth = savgol_filter(X_train, 11, 3, axis=1)
X_val_smooth = savgol_filter(X_val, 11, 3, axis=1)

experiments = [
    ("Smoothed", X_train_smooth, X_val_smooth),
    ("Smoothed + L2", normalize(X_train_smooth), normalize(X_val_smooth)),
]

print("\nValidation comparison")
print(f"As provided: accuracy={accuracy_score(y_val, predictions):.3f}, "
      f"macro F1={f1_score(y_val, predictions, average='macro'):.3f}")

for name, train_spectra, val_spectra in experiments:
    candidate = clone(model)
    candidate.fit(train_spectra, y_train)
    predicted = candidate.predict(val_spectra)
    print(f"{name}: accuracy={accuracy_score(y_val, predicted):.3f}, "
          f"macro F1={f1_score(y_val, predicted, average='macro'):.3f}")

print("\nRandom forest validation comparison")

forest_inputs = [("As provided", X_train, X_val), *experiments]

for name, train_spectra, val_spectra in forest_inputs:
    forest = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=2
    )
    forest.fit(train_spectra, y_train)
    predicted = forest.predict(val_spectra)

    accuracy = accuracy_score(y_val, predicted)
    macro_f1 = f1_score(y_val, predicted, average="macro")
    print(f"{name}: accuracy={accuracy:.3f}, macro F1={macro_f1:.3f}")

# Refit the selected pipeline on training and validation data.
X_fit = normalize(np.vstack([X_train_smooth, X_val_smooth]))
y_fit = np.concatenate([y_train, y_val])

final_model = clone(model)
final_model.fit(X_fit, y_fit)

# Apply the same preprocessing to the held-out test spectra.
test = np.load("data/X_test.npy")
test_labels = np.load("data/y_test.npy").ravel().astype(int)
keep_test = np.isin(test_labels, np.arange(5))
X_test = normalize(savgol_filter(test[keep_test], 11, 3, axis=1))
y_test = test_labels[keep_test]

test_predictions = final_model.predict(X_test)

print(f"\nHeld-out test | {len(y_test)} spectra")
print(classification_report(y_test, test_predictions, digits=3, zero_division=0))

ConfusionMatrixDisplay.from_predictions(
    y_test, test_predictions, labels=range(5), cmap="Blues", values_format="d"
)
plt.title("Selected model on held-out test spectra")
plt.tight_layout()
plt.savefig("test_confusion.png", dpi=150)

wavenumbers = np.load("data/wavenumbers.npy").ravel()
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

for ax, spectra, labels, title in [
    (axes[0], X_train, y_train, "Reference training"),
    (axes[1], X_val, y_val, "Validation"),
]:
    for isolate_id in (0, 1):
        mean = spectra[labels == isolate_id].mean(axis=0)
        ax.plot(wavenumbers, mean, label=f"Isolate {isolate_id}")

    ax.set_title(title)
    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_xlim(400, 650)
    ax.legend()

axes[0].set_ylabel("Mean normalized intensity")
fig.tight_layout()
fig.savefig("isolate_0_vs_1.png", dpi=150)