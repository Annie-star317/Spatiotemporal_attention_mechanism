from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO
from python_scripts.PPO.PPO_PPOnet_attention_original_base import AttentionFusionAblationActorCriticBase


class ActorCritic(AttentionFusionAblationActorCriticBase):
    spatial_fusion_mode = "cross_attention"
    final_fusion_mode = "concat"
    temporal_fusion_mode = "cross_attention"
