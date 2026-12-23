import csv

import torch
import torch.nn as nn
import torch.nn.functional as F

from python_scripts.PPO.PPO_PPOnet_attention4_1 import BidirectionalCrossAttentionBlock
from python_scripts.PPO.PPO_PPOnet_attention_original_base import StrictFourOneVariantActorCriticBase


class LowRankMultimodalFusion(nn.Module):
    """Lightweight low-rank multimodal fusion for token-wise two-branch fusion."""

    def __init__(self, input_dim_a, input_dim_b, output_dim, rank=4, dropout=0.1):
        super().__init__()
        self.rank = rank
        self.output_dim = output_dim

        self.factor_a = nn.Parameter(torch.empty(rank, input_dim_a + 1, output_dim))
        self.factor_b = nn.Parameter(torch.empty(rank, input_dim_b + 1, output_dim))
        self.fusion_weights = nn.Parameter(torch.ones(rank))
        self.fusion_bias = nn.Parameter(torch.zeros(output_dim))

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.factor_a)
        nn.init.xavier_uniform_(self.factor_b)
        nn.init.ones_(self.fusion_weights)
        nn.init.zeros_(self.fusion_bias)

    def forward(self, x_a, x_b):
        ones_a = torch.ones(*x_a.shape[:-1], 1, device=x_a.device, dtype=x_a.dtype)
        ones_b = torch.ones(*x_b.shape[:-1], 1, device=x_b.device, dtype=x_b.dtype)
        x_a_aug = torch.cat([x_a, ones_a], dim=-1)
        x_b_aug = torch.cat([x_b, ones_b], dim=-1)

        proj_a = torch.einsum("bti,rio->btro", x_a_aug, self.factor_a)
        proj_b = torch.einsum("bti,rio->btro", x_b_aug, self.factor_b)
        fused = proj_a * proj_b
        fused = torch.einsum("btro,r->bto", fused, self.fusion_weights) + self.fusion_bias
        fused = self.activation(fused)
        fused = self.dropout(fused)
        return self.norm(fused)


class AttentionLMFAblationActorCriticBase(StrictFourOneVariantActorCriticBase):
    """
    All-attention ablation base with configurable fusion styles:
    spatial branch fusion, final spatial-temporal fusion, temporal branch fusion.
    """

    image_spatial_mode = "attention"
    state_spatial_mode = "attention"
    image_temporal_mode = "attention"
    state_temporal_mode = "attention"

    spatial_fusion_mode = "cross_attention"
    final_fusion_mode = "cross_attention"
    temporal_fusion_mode = "cross_attention"

    def __init__(self, act_dim):
        super().__init__(act_dim)
        self.final_cross_attention = BidirectionalCrossAttentionBlock(dim=64, heads=1, dropout=0.1)
        self.spatial_lmf = LowRankMultimodalFusion(32, 32, 64, rank=4, dropout=0.1)
        self.temporal_lmf = LowRankMultimodalFusion(32, 32, 64, rank=4, dropout=0.1)
        self.final_lmf = LowRankMultimodalFusion(64, 64, 128, rank=4, dropout=0.1)

        self._validate_fusion_mode(self.spatial_fusion_mode, "spatial_fusion_mode")
        self._validate_fusion_mode(self.final_fusion_mode, "final_fusion_mode")
        self._validate_fusion_mode(self.temporal_fusion_mode, "temporal_fusion_mode")

    @staticmethod
    def _validate_fusion_mode(mode, attr_name):
        valid_modes = {"cross_attention", "lmf"}
        if mode not in valid_modes:
            raise ValueError(f"{attr_name} must be one of {valid_modes}, got {mode!r}")

    @staticmethod
    def _align_token_lengths(tokens_a, tokens_b):
        if tokens_a.shape[1] == tokens_b.shape[1]:
            return tokens_a, tokens_b
        if tokens_a.shape[1] == 1:
            tokens_a = tokens_a.repeat(1, tokens_b.shape[1], 1)
            return tokens_a, tokens_b
        if tokens_b.shape[1] == 1:
            tokens_b = tokens_b.repeat(1, tokens_a.shape[1], 1)
            return tokens_a, tokens_b
        raise ValueError(
            f"Cannot align token lengths: {tokens_a.shape[1]} vs {tokens_b.shape[1]}"
        )

    def _fuse_spatial_features(self, image_spatial, state_spatial):
        if self.spatial_fusion_mode == "cross_attention":
            spatial_img_ctx, spatial_state_ctx = self.spatial_cross_attention(image_spatial, state_spatial)
            spatial_img_ctx, spatial_state_ctx = self._align_token_lengths(spatial_img_ctx, spatial_state_ctx)
            spatial_features = torch.cat([spatial_img_ctx, spatial_state_ctx], dim=-1)
            return self.spatial_projector(spatial_features)

        image_spatial, state_spatial = self._align_token_lengths(image_spatial, state_spatial)
        spatial_features = self.spatial_lmf(image_spatial, state_spatial)
        return self.spatial_projector(spatial_features)

    def _fuse_temporal_features(self, temporal_img_out, temporal_state_out):
        if self.temporal_fusion_mode == "cross_attention":
            temporal_img_ctx, temporal_state_ctx = self.temporal_cross_attention(
                temporal_img_out,
                temporal_state_out,
            )
            temporal_features = torch.cat([temporal_img_ctx, temporal_state_ctx], dim=-1)
            return self.temporal_projector(temporal_features)

        temporal_img_out, temporal_state_out = self._align_token_lengths(
            temporal_img_out,
            temporal_state_out,
        )
        temporal_features = self.temporal_lmf(temporal_img_out, temporal_state_out)
        return self.temporal_projector(temporal_features)

    def _fuse_final_features(self, spatial_features, temporal_features):
        temporal_summary = temporal_features.mean(dim=1, keepdim=True)
        spatial_summary = spatial_features.mean(dim=1, keepdim=True)

        if self.final_fusion_mode == "cross_attention":
            spatial_summary, temporal_summary = self.final_cross_attention(spatial_summary, temporal_summary)
            final_features = torch.cat([temporal_summary, spatial_summary], dim=-1)
            return self.final_projector(final_features)

        final_features = self.final_lmf(spatial_summary, temporal_summary)
        return self.final_projector(final_features)

    def forward(self, img, state):
        img, st_t = self._normalize_inputs(img, state)
        image_spatial = self.image_spatial_encoder(img)
        graph_result = self.creat_graph(st_t)
        state_spatial = self.state_graph_encoder(graph_result)

        spatial_features = self._fuse_spatial_features(image_spatial, state_spatial)

        state_temporal_seed = self.state_temporal_projector(st_t)
        temporal_img_out = self._encode_temporal_sequence(
            image_spatial,
            self.buffer_img,
            self.image_temporal_encoder,
            self.update_buffer_img,
        )
        temporal_state_out = self._encode_temporal_sequence(
            state_temporal_seed,
            self.buffer_state,
            self.state_temporal_encoder,
            self.update_buffer_state,
        )
        temporal_features = self._fuse_temporal_features(temporal_img_out, temporal_state_out)

        final_features = self._fuse_final_features(spatial_features, temporal_features)

        pooled = final_features.mean(dim=1)
        mu = self.mu_layer(pooled)
        raw_log_std = self.log_std_layer(pooled)
        raw_log_std = torch.clamp(raw_log_std, min=self.log_std_min * 2, max=self.log_std_max * 2)
        sigma = F.softplus(raw_log_std) + 1e-6

        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
        sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=1e-6)

        value = self.critic(pooled)
        value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
        try:
            csv_file_path = "F:\\project_Spatiotemporal_attention_mechanism\\python_scripts\\PPO\\PPO_PPOnet_attention_new.csv"
            with open(csv_file_path, mode="a", newline="") as file:
                writer2 = csv.writer(file)
                writer2.writerow(
                    [
                        mu.detach().cpu().numpy().tolist(),
                        sigma.detach().cpu().numpy().tolist(),
                        value.detach().cpu().numpy().tolist(),
                    ]
                )
        except Exception:
            pass
        return mu, sigma, value
