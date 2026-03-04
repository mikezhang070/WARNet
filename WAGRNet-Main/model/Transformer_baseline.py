import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)         # (L, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (L, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, L, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (B, T, d_model)
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class Transformer_Baseline(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.horizon = args.horizon
        self.d_model = args.rnn_units
        self.input_proj = nn.Linear(self.num_nodes, self.d_model)
        self.pos_encoder = PositionalEncoding(self.d_model, dropout=0.0)
        if self.d_model % 8 == 0:
            nhead = 8
        elif self.d_model % 4 == 0:
            nhead = 4
        else:
            nhead = 1

        # TransformerEncoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=self.d_model * 4,
            dropout=0.1,
            batch_first=True,  # B, T, E
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=max(1, args.num_layers)
        )
        self.proj = nn.Linear(self.d_model, self.horizon * self.num_nodes)

    def forward(self, source, i=None):
        x = source[..., 0]
        x = self.input_proj(x)
        x = self.pos_encoder(x)  # (B, T, d_model)
        enc_out = self.encoder(x)  # (B, T, d_model)
        last = enc_out[:, -1, :]
        pred = self.proj(last)  # (B, horizon * N)
        pred = pred.view(-1, self.horizon, self.num_nodes, 1)

        return pred
