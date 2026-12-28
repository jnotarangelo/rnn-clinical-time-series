import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class MeanPoolingLSTMClassifier(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int = 1, num_classes = 4):
        super(MeanPoolingLSTMClassifier, self).__init__()
        self.name = "LSTMMeanPooling"
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, signals, lengths):
        # signals: (batch, seq_len), lengths: (batch,)
        signals = signals.unsqueeze(-1)
        sequence_length = signals.shape[1]
        packed = pack_padded_sequence(signals, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, (h_n, c_n )= self.lstm(packed)
        # (batch, seq_len, hidden_size)
        output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=sequence_length)
        # Build a mask that excludes padded timesteps
        positions = torch.arange(sequence_length, device=signals.device).unsqueeze(0)
        mask = (positions < lengths.to(signals.device).unsqueeze(1)).unsqueeze(-1)
        mask = mask.to(dtype=output.dtype)
        # Mean
        summed = (output * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        return self.fc(pooled)