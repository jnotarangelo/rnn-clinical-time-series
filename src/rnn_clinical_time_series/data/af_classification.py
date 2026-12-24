"""Loading utilities for the PhysioNet/CinC Challenge 2017 dataset.

Each recording is made of three pieces of information:
- a .hea header file (plain text): sampling rate, number of samples, gain;
- a .mat file (MATLAB format): the raw ECG signal as int16 ADC units;
- a label in REFERENCE-v3.csv: N (normal), A (atrial fibrillation),
  O (other rhythm), ~ (too noisy to classify).

All metadata (sampling rate, gain, adc_zero) is read from each record's
own header rather than assumed to be constant. In this dataset the values
happen to be uniform (fs = 300 Hz, gain = 1000/mV, adc_zero = 0, verified
on the full training set), but the code does not rely on that: if a record
ever differs, it is handled correctly.

Interface contract (the sleep dataset module will expose the same functions):
- load_labels() -> dict[str, str]
- load_recording(record_id, labels) -> (signal_mV, fs, label)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

# This file lives at <root>/src/rnn_clinical_time_series/data/<module>.py,
# so parents[3] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "AF_classification"
SIGNALS_DIR = DATA_DIR / "training2017"
LABELS_CSV = DATA_DIR / "REFERENCE-v3.csv"

# Class names as they appear in REFERENCE-v3.csv.
# Models output integers, not letters, so we also define the encoding:
# N -> 0, A -> 1, O -> 2, ~ -> 3.
CLASSES = ["N", "A", "O", "~"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def parse_header(hea_path: Path) -> dict:
    """Parse a .hea header file and return its metadata as a dict.

    Line 1: record_name n_signals fs n_samples time date
    Line 2: file format gain adc_resolution adc_zero initial_value checksum
            block_size description
    """
    lines = hea_path.read_text().splitlines()
    first = lines[0].split()
    second = lines[1].split()
    return {
        "record_name": first[0],
        "n_signals": int(first[1]),
        "fs": int(first[2]),
        "n_samples": int(first[3]),
        "gain": second[2],  # e.g. "1000/mV"
        "adc_resolution": int(second[3]),
        "adc_zero": int(second[4]),
        "description": second[-1],
    }


def parse_gain(gain_field: str) -> float:
    """Parse a WFDB gain field into ADC units per physical unit.

    Examples: "1000/mV" -> 1000.0, "200" -> 200.0.
    """
    return float(gain_field.split("/")[0])


def load_signal(mat_path: Path, gain: float, adc_zero: int) -> np.ndarray:
    """Load the raw signal from a .mat file and convert it to mV.

    The conversion uses the record's own header values:
    mV = (raw - adc_zero) / gain.

    Returns a float32 array of shape (n_samples,).
    """
    raw = loadmat(mat_path)["val"].squeeze()  # (1, n_samples) -> (n_samples,)
    return (raw.astype(np.float32) - adc_zero) / gain


def load_labels(csv_path: Path = LABELS_CSV) -> dict[str, str]:
    """Load REFERENCE-v3.csv and return {record_id: label}."""
    df = pd.read_csv(csv_path, header=None, names=["record_id", "label"])
    return dict(zip(df["record_id"], df["label"]))


def load_recording(record_id: str, labels: dict[str, str]) -> tuple[np.ndarray, int, str]:
    """Load one recording end to end.

    Returns (signal_mV, fs, label): the ECG in mV as a float32 array of
    shape (n_samples,), the sampling rate in Hz read from the record's own
    header, and the class label.

    The labels dict is passed in (loaded once with load_labels) so the
    CSV is not re-read from disk on every call.
    """
    header = parse_header(SIGNALS_DIR / f"{record_id}.hea")
    signal = load_signal(
        SIGNALS_DIR / f"{record_id}.mat",
        gain=parse_gain(header["gain"]),
        adc_zero=header["adc_zero"],
    )

    # Sanity check: the header is a claim, the signal is the reality.
    # Always cross-check the two before trusting either.
    assert len(signal) == header["n_samples"], f"Length mismatch for {record_id}"

    return signal, header["fs"], labels[record_id]
