from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO
from python_scripts.PPO.PPO_PPOnet_attention5_2_base import AttentionLMFAblationActorCriticBase


class ActorCritic(AttentionLMFAblationActorCriticBase):
    spatial_fusion_mode = "cross_attention"
    final_fusion_mode = "cross_attention"
    temporal_fusion_mode = "lmf"
