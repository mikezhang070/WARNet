import torch
import torch.nn as nn


class GRU_Baseline(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.horizon = args.horizon

        input_size = self.num_nodes
        hidden_size = args.rnn_units
        num_layers = args.num_layers

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.proj = nn.Linear(hidden_size, self.horizon * self.num_nodes)

    def forward(self, source, i=None):
        x = source[..., 0]
        out, h = self.gru(x)          # out: (B, T, H), h: (num_layers, B, H)
        last = out[:, -1, :]          # (B, H)
        pred = self.proj(last)        # (B, horizon * N)
        pred = pred.view(-1, self.horizon, self.num_nodes, 1)

        return pred
