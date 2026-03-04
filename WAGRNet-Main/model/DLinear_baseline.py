import torch
import torch.nn as nn


class DLinear_Baseline(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.horizon = args.horizon
        self.seq_len = args.lag
        self.linear = nn.Linear(self.seq_len, self.horizon)

    def forward(self, source, i=None):
        x = source[..., 0]                    # (B, T, N)
        if x.size(1) != self.seq_len:
            raise ValueError(f"[DLinear_Baseline] expected T={self.seq_len}, got {x.size(1)}")
        x = x.permute(0, 2, 1)               # (B, N, T)
        y = self.linear(x)                   # (B, N, horizon)
        y = y.permute(0, 2, 1).unsqueeze(-1)  # (B, horizon, N, 1)

        return y
