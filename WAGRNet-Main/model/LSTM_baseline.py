import torch
import torch.nn as nn


class LSTM_Baseline(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.horizon = args.horizon
        self.hidden_dim = args.rnn_units
        self.num_layers = args.num_layers
        self.lstm = nn.LSTM(
            input_size=self.num_nodes, 
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True
        )
        self.proj = nn.Linear(self.hidden_dim, self.horizon * self.num_nodes)

    def forward(self, source, i=None):
        x = source[..., 0]
        out, (h_n, c_n) = self.lstm(x)      # out: (B, T, hidden_dim)
        last = out[:, -1, :]                # (B, hidden_dim)
        pred = self.proj(last)              # (B, horizon * N)
        pred = pred.view(-1, self.horizon, self.num_nodes, 1)

        return pred
