import torch
import torch.nn as nn


class GAMChannelAttention(nn.Module):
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
        b, c, h, w = x.shape
        x_perm = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        attn = self.sigmoid(self.mlp(x_perm)).reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x * attn


class GAMSpatialAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        hidden_channels = max(1, channels // reduction_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = self.sigmoid(self.conv(x))
        return x * attn


class GAMAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        self.channel_attention = GAMChannelAttention(channels, reduction_ratio=reduction_ratio)
        self.spatial_attention = GAMSpatialAttention(channels, reduction_ratio=reduction_ratio)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x
