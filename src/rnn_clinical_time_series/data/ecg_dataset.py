import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import scipy.signal

from rnn_clinical_time_series.data.ecg_recording_loader import (
    LABEL_TO_ID,
    load_recording,
)


class ECGDataset(Dataset):
    def __init__(self, record_ids: list[str], labels: dict[str, str], downsample_factor: int = 1):
        self.record_ids = record_ids
        self.labels = labels
        self.downsample_factor = downsample_factor # 1 = no downsampling — stride=1

    def __len__(self) -> int:
        return len(self.record_ids)

    def __getitem__(self, index: int):
        record_id = self.record_ids[index]
        signal, fs, label = load_recording(record_id, self.labels)
        signal = scipy.signal.resample_poly(signal, 1, self.downsample_factor) # DOWNSAMPLING
        label_id = LABEL_TO_ID[label]
        return signal, label_id

def collate_fn(batch, max_len):
    signals, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in signals])
    padded = pad_sequence([torch.from_numpy(s) for s in signals], batch_first=True, padding_value=0)
    if max_len is not None:
        padded = padded[:, :max_len]  # TRUNCATION: keep at most max_len samples
        lengths = lengths.clamp(max=max_len)
    return padded, torch.tensor(labels), lengths