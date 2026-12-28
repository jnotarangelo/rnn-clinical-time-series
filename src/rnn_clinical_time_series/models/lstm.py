import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class LSTMClassifier(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int = 1, num_classes = 4):
        super(LSTMClassifier, self).__init__()
        self.name = "LSTM"
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, signals, lengths):
        # signals: (batch, seq_len), lengths: (batch,)
        signals = signals.unsqueeze(-1)
        packed = pack_padded_sequence(signals, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, c_n )= self.lstm(packed)
        return self.fc(h_n[-1])