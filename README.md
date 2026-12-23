# RNN on Clinical Time Series

Hands-on deep learning project on **recurrent neural networks (RNNs)** applied
to clinical time series. The goal is to build solid intuition on sequence
modeling with PyTorch: comparing a vanilla RNN against an LSTM, studying how
hyperparameters (hidden size, number of layers) affect performance, and
analyzing *why* each architecture behaves the way it does.

## Context

**Main task — many-to-one classification.** Given a short single-lead ECG
recording (a variable-length sequence, 9 to 60 seconds), predict the heart
rhythm class: normal sinus rhythm, atrial fibrillation (AF), other rhythm, or
too noisy to classify. Because recordings have irregular lengths, the models
must handle variable-length sequences natively (padding + masking).

**Planned extensions** (time permitting): pooling strategies with an emphasis
on attention pooling for interpretability, and a **many-to-many** task
(sequence labeling) on sleep staging with the
[Sleep-EDFx dataset](https://physionet.org/content/sleep-edfx/1.0.0/).

## Dataset

Main dataset: **PhysioNet/Computing in Cardiology Challenge 2017** —
*AF Classification from a Short Single Lead ECG Recording*.
<https://physionet.org/content/challenge-2017/1.0.0/>

- 8,528 training recordings of single-lead ECG, collected with the AliveCor
  hand-held device (patient-initiated recordings).
- Sampled at 300 Hz, band-pass filtered (0.5-40 Hz), 9-60 s per recording.
- 4 classes: `N` (normal), `A` (atrial fibrillation), `O` (other rhythm),
  `~` (too noisy to classify).
- Each recording is a pair of files: a `.hea` header (WFDB-style metadata:
  sampling rate, number of samples, gain) and a `.mat` file (raw signal as
  int16; gain is 1000 ADC units per mV, so mV = raw / 1000).
- Labels: `REFERENCE-v3.csv` (latest corrected label version).

Data is **not** versioned in this repository (see `.gitignore`): download the
training set from the link above and place it under
`data/raw/AF_classification/`.

### Citation

If you use this dataset, please cite the challenge paper:

> Clifford, G. D., Liu, C., Moody, D. B., Lehman, L.-W. H., Silva, I., Li, Q.,
> Johnson, A. E. W., & Mark, R. G. (2017). AF classification from a short
> single lead ECG recording: the PhysioNet/Computing in Cardiology Challenge
> 2017. *Computing in Cardiology*, 44.
> <https://doi.org/10.22489/CinC.2017.065-469>

as well as the PhysioNet platform:

> Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P.
> Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E.
> (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a new
> research resource for complex physiologic signals. *Circulation*, 101(23),
> e215-e220. <https://doi.org/10.1161/01.CIR.101.23.e215>

## Tools

[PyTorch](https://pytorch.org/) · [uv](https://docs.astral.sh/uv/) ·
[TensorBoard](https://www.tensorflow.org/tensorboard) ·
[Hydra](https://hydra.cc/) · scikit-learn · Jupyter

## Project structure

```
├── data/                              # not versioned (gitignored)
│   └── raw/AF_classification/         # Challenge 2017: training2017/ + REFERENCE-v3.csv
├── notebooks/                         # one notebook per project phase (EDA, baselines, ...)
├── src/rnn_clinical_time_series/
│   ├── data/                          # one loading module per dataset (same interface)
│   ├── models/                        # RNN, LSTM, attention pooling
│   └── training/                      # training loop, evaluation
├── configs/                           # Hydra configs
└── reports/figures/                   # figures for the final report
```

## Getting started

```bash
uv sync                         # install dependencies
uv run jupyter notebook         # explore the data in notebooks/
uv run tensorboard --logdir runs/   # monitor training runs
```

## Author

Julien Notarangelo — Master's coursework project on recurrent neural networks.
