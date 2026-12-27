import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from rnn_clinical_time_series.data.ecg_recording_loader import (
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

    def __getitem__(self, index: int):
        record_id = self.record_ids[index]
        signal, fs, label = load_recording(record_id, self.labels)
        label_id = LABEL_TO_ID[label]
        return signal, label_id

def collate_fn(batch):
    signals, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in signals])
    padded = pad_sequence([torch.from_numpy(s) for s in signals], batch_first=True, padding_value=0)
    return padded, torch.tensor(labels), lengths