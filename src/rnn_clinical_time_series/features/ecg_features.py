"""Handcrafted per-recording features for the tabular baseline (Roadmap Phase 4).

Each variable-length ECG recording is summarized into a fixed-size feature
vector. This is what allows tabular models (logistic regression, random
forest) to consume recordings of 9 to 60 seconds without any padding or
truncation: the sequence dimension is collapsed by hand instead of being
learned by a recurrent network.

Two feature families:
- amplitude and duration statistics (no peak detection needed);
- rhythm features from detected QRS peaks: heart rate and RR-interval
  variability. AF is an "irregularly irregular" rhythm, so RR variability
  is the clinically motivated feature family for this dataset.

The extraction is cached on disk (data/processed/features.csv, gitignored)
and resumable: records already in the cache are not recomputed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from rnn_clinical_time_series.data.ecg_recording_loader import (
    PROJECT_ROOT,
    load_recording,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CACHE = PROCESSED_DIR / "features.csv"

# Two QRS complexes cannot be closer than ~0.3 s (refractory period).
REFRACTORY_S = 0.3
# Prominence threshold in mV. Typical peak-to-peak amplitude is 1-3 mV, so
# 0.3 mV keeps real QRS complexes while rejecting most baseline wiggle.
# Noisy records will over-detect peaks; that is acceptable for a baseline
# and is visible in the n_peaks / peaks_per_s features.
PEAK_PROMINENCE_MV = 0.3

FEATURE_NAMES = [
    "duration_s",
    "amplitude_mean",
    "amplitude_std",
    "amplitude_min",
    "amplitude_max",
    "amplitude_ptp",
    "amplitude_median",
    "amplitude_iqr",
    "n_peaks",
    "peaks_per_s",
    "hr_mean_bpm",
    "rr_mean_s",
    "rr_std_s",
    "rr_rmssd_s",
]


def extract_features(signal: np.ndarray, fs: int) -> dict:
    """Summarize one recording (signal in mV, sampling rate fs) into features."""
    duration_s = len(signal) / fs
    features = {
        "duration_s": duration_s,
        "amplitude_mean": float(np.mean(signal)),
        "amplitude_std": float(np.std(signal)),
        "amplitude_min": float(np.min(signal)),
        "amplitude_max": float(np.max(signal)),
        "amplitude_ptp": float(np.ptp(signal)),
        "amplitude_median": float(np.median(signal)),
        "amplitude_iqr": float(
            np.percentile(signal, 75) - np.percentile(signal, 25)
        ),
    }

    # Rhythm features: QRS peak detection with a refractory period.
    peaks, _ = find_peaks(
        signal,
        distance=int(REFRACTORY_S * fs),
        prominence=PEAK_PROMINENCE_MV,
    )
    features["n_peaks"] = len(peaks)
    features["peaks_per_s"] = len(peaks) / duration_s
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs  # RR intervals in seconds
        features["hr_mean_bpm"] = 60.0 / float(np.mean(rr))
        features["rr_mean_s"] = float(np.mean(rr))
        features["rr_std_s"] = float(np.std(rr))
        # RMSSD: root mean square of successive RR differences, a standard
        # short-term heart-rate-variability measure.
        features["rr_rmssd_s"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    else:
        # Too few beats to estimate rhythm: neutral values. The model can
        # rely on n_peaks to know this record had too few detections.
        features["hr_mean_bpm"] = 0.0
        features["rr_mean_s"] = 0.0
        features["rr_std_s"] = 0.0
        features["rr_rmssd_s"] = 0.0
    return features


def build_feature_table(
    record_ids: list[str],
    labels: dict[str, str],
    cache_path: Path = DEFAULT_CACHE,
    save_every: int = 500,
    verbose: bool = True,
) -> pd.DataFrame:
    """Extract features for record_ids, with a resumable on-disk cache.

    Returns a DataFrame indexed by record_id with one column per feature,
    reindexed on record_ids (failed records, if any, appear as NaN rows).
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        rows = pd.read_csv(cache_path, index_col=0).to_dict(orient="index")
    else:
        rows = {}

    todo = [rid for rid in record_ids if rid not in rows]
    failures = []
    for i, rid in enumerate(todo):
        try:
            signal, fs, _ = load_recording(rid, labels)
            rows[rid] = extract_features(signal, fs)
        except Exception as exc:  # keep going, report at the end
            failures.append((rid, str(exc)))
        if verbose and (i + 1) % save_every == 0:
            print(f"{i + 1}/{len(todo)} extracted", flush=True)
        if (i + 1) % save_every == 0:
            pd.DataFrame.from_dict(rows, orient="index").to_csv(cache_path)

    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "record_id"
    table.to_csv(cache_path)
    if failures:
        print(f"{len(failures)} failures, e.g. {failures[:5]}")
    return table.reindex(record_ids)
