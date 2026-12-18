# Raman Spectra Classification

I built a Python project to classify five bacterial and yeast reference
isolates using published Raman spectra. I compared PCA plus logistic
regression with random forest and tested three preprocessing options.

## Results

The best validation pipeline used Savitzky–Golay smoothing, L2 normalization,
PCA, and logistic regression. It achieved **71.2% accuracy** and
**0.643 macro F1** on **500 held-out spectra**.

The model predicted all 100 spectra from isolate 1 as isolate 0. My analysis
showed that a difference around 480–550 cm⁻¹ between the two isolates was
much smaller in the validation data than in the training data.

![Held-out test confusion matrix](test_confusion.png)

## Run locally

Use Python 3.13. Download the data from the
[original authors' repository](https://github.com/csho33/bacteria-ID#data).
Place `wavenumbers.npy` and the `X_` and `y_` arrays for `reference`,
`finetune`, and `test` in the `data/` folder.

```bash
python -m pip install -r requirements.txt
python plot_spectrum.py
python plot_pca.py
python train_baseline.py
```