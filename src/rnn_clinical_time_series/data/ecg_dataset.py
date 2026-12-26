import numpy as np
import torch
from torch.utils.data import Dataset

from rnn_clinical_time_series.data.af_classification import (
    LABEL_TO_ID,
    load_labels,
    load_recording,
)


class ECGDataset(Dataset):
    def __init__(self, record_ids: list[str], labels: dict[str, str]):
        self.record_ids = record_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.record_ids)

    def __getitem__(self, idx: int):
        record_id = self.record_ids[idx]
        signal, fs, label = load_recording(record_id, self.labels)
        label_id = LABEL_TO_ID[label]
        return signal, label_id

def collate_fn(batch):
    signals, labels = zip(*batch)
    len_signals = [len(signals[idx]) for idx in range(len(signals))]
    max_len = max(len_signals)
    padding = np.zeros((len(batch), max_len), dtype=np.float32)
    for idx in range(len(signals)):
        padding[idx, :len_signals[idx]] = signals[idx]
    return torch.tensor(padding, dtype=torch.float32), torch.tensor(labels, dtype=torch.long), torch.tensor(len_signals, dtype=torch.long)