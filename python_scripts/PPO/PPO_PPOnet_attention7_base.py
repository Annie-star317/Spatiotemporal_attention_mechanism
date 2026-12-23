import torch
import torch.nn as nn

from python_scripts.PPO.PPO_PPOnet_attention_original_base import AttentionFusionAblationActorCriticBase


class ImageSpatialFCEncoder(nn.Module):
    """Image spatial ablation: keep the conv stem, remove CBAM, use one FC head."""

    def __init__(self, output_dim=32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(64)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 8 * 8, output_dim)

    def forward(self, img):
        x = self.conv1(img)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        x_min = x.min(dim=1, keepdim=True)[0]
        x_max = x.max(dim=1, keepdim=True)[0]
        x = (x - x_min) / (x_max - x_min + 1e-8)
        return x.unsqueeze(1)


class StateSpatialFCEncoder(nn.Module):
    """Servo spatial ablation: keep graph message passing, replace attention with one FC head."""

    def __init__(self, output_dim=32):
        super().__init__()
        import torch_geometric.nn as tgnn

        self.conv1 = tgnn.SAGEConv(1, 16, normalize=True)
        self.bn1 = tgnn.BatchNorm(16)
        self.fc = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def forward_single(self, graph):
        x = graph.x
        edge_index = graph.edge_index

        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc(x)
        mn = x.min()
        mx = x.max()
        return (x - mn) / (mx - mn + 1e-8)

    def forward(self, graph_result):
        if isinstance(graph_result, list):
            batch_graph_feats = [self.forward_single(graph).unsqueeze(0) for graph in graph_result]
            return torch.cat(batch_graph_feats, dim=0)
        return self.forward_single(graph_result).unsqueeze(0)


class TemporalFCEncoder(nn.Module):
    """Temporal ablation: keep the buffer sequence, replace attention with one FC head."""

    def __init__(self, input_dim=32):
        super().__init__()
        self.fc = nn.Linear(input_dim, input_dim)
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, sequence):
        pooled = sequence.mean(dim=1, keepdim=True)
        return self.norm(self.fc(pooled))


class LinearReplacementAblationActorCriticBase(AttentionFusionAblationActorCriticBase):
    """
    7-x ablation base.
    Selected spatiotemporal attention branches are replaced by one linear layer.
    """

    replace_image_spatial = False
    replace_state_spatial = False
    replace_image_temporal = False
    replace_state_temporal = False

    def __init__(self, act_dim):
        super().__init__(act_dim)

        if self.replace_image_spatial:
            self.image_spatial_encoder = ImageSpatialFCEncoder(output_dim=32)

        if self.replace_state_spatial:
            self.state_graph_encoder = StateSpatialFCEncoder(output_dim=32)

        if self.replace_image_temporal:
            self.image_temporal_encoder = TemporalFCEncoder(input_dim=32)

        if self.replace_state_temporal:
            self.state_temporal_encoder = TemporalFCEncoder(input_dim=32)
