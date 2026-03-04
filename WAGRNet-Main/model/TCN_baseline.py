import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        # x: (B, C, L)
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.final_relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.final_relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.0):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            padding = (kernel_size - 1) * dilation
            layers.append(
                TemporalBlock(
                    in_ch, out_ch,
                    kernel_size, stride=1,
                    dilation=dilation,
                    padding=padding,
                    dropout=dropout
                )
            )
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, C, L)
        return self.network(x)


class TCN_Baseline(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.horizon = args.horizon

        hidden_dim = args.rnn_units     
        num_levels = max(1, args.num_layers)
        kernel_size = 3
        dropout = 0.0

        self.tcn = TemporalConvNet(
            num_inputs=self.num_nodes,
            num_channels=[hidden_dim] * num_levels,
            kernel_size=kernel_size,
            dropout=dropout
        )

        self.proj = nn.Linear(hidden_dim, self.horizon * self.num_nodes)

    def forward(self, source, i=None):
        x = source[..., 0]
        x = x.permute(0, 2, 1)  # (B, N, T)
        y = self.tcn(x)
        last = y[:, :, -1]
        pred = self.proj(last)         # (B, horizon * N)
        pred = pred.view(-1, self.horizon, self.num_nodes, 1)

        return pred
