import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class VanillaRNN(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int = 1, num_classes: int = 4):
        super().__init__()
        self.name = 'VanillaRNN'
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, signals, lengths):
        # signals: (batch, seq_len), lengths: (batch,)
        signals = signals.unsqueeze(-1)
        packed = pack_padded_sequence(signals, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.rnn(packed)
        return self.fc(h_n[-1])