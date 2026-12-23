import torch
import torch.nn as nn


class SequenceGAMChannelAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        hidden_channels = max(1, channels // reduction_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = self.sigmoid(self.mlp(x))
        return x * attn


class SequenceGAMSpatialAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        hidden_channels = max(1, channels // reduction_ratio)
        self.conv = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, channels, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(1, channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        seq_first = x.transpose(1, 2)
        attn = self.sigmoid(self.conv(seq_first)).transpose(1, 2)
        return x * attn


class SequenceGAM(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        self.channel_attention = SequenceGAMChannelAttention(channels, reduction_ratio=reduction_ratio)
        self.spatial_attention = SequenceGAMSpatialAttention(channels, reduction_ratio=reduction_ratio)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x
