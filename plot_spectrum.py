import numpy as np
import matplotlib.pyplot as plt

spectra = np.load("data/X_reference.npy", mmap_mode="r")
labels = np.load("data/y_reference.npy").ravel()
wavenumbers = np.load("data/wavenumbers.npy").ravel()

print("Spectra shape:", spectra.shape)
print("Number of isolate labels:", np.unique(labels).size)

plt.plot(wavenumbers, spectra[0], linewidth=1)
plt.xlabel("Raman shift (cm⁻¹)")
plt.ylabel("Normalized intensity")
plt.title(f"First spectrum — isolate ID {int(labels[0])}")
plt.tight_layout()
plt.savefig("first_spectrum.png", dpi=150)

same_isolate = labels == labels[0]
mean_spectrum = spectra[same_isolate].mean(axis=0)

plt.figure()
plt.plot(wavenumbers, spectra[0], alpha=0.4, label="One spectrum")
plt.plot(wavenumbers, mean_spectrum, linewidth=2, label="Mean of isolate 0")
plt.xlabel("Raman shift (cm⁻¹)")
plt.ylabel("Normalized intensity")
plt.legend()
plt.tight_layout()
plt.savefig("spectrum_vs_mean.png", dpi=150)

plt.figure(figsize=(9, 5))

for isolate_id in range(5):
    isolate_spectra = spectra[labels == isolate_id]
    mean = isolate_spectra.mean(axis=0)
    plt.plot(wavenumbers, mean, label=f"Isolate {isolate_id}")

plt.xlabel("Raman shift (cm⁻¹)")
plt.ylabel("Mean normalized intensity")
plt.title("Mean Raman spectra for five isolates")
plt.legend()
plt.tight_layout()
plt.savefig("five_isolate_means.png", dpi=150)

from scipy.signal import savgol_filter

original = spectra[0]
smoothed = savgol_filter(original, window_length=11, polyorder=3)

plt.figure(figsize=(9, 4))
plt.plot(wavenumbers, original, alpha=0.45, label="As provided")
plt.plot(wavenumbers, smoothed, linewidth=2, label="Smoothed")
plt.xlim(950, 1120)
plt.xlabel("Raman shift (cm⁻¹)")
plt.ylabel("Normalized intensity")
plt.legend()
plt.tight_layout()
plt.savefig("smoothing_comparison.png", dpi=150)