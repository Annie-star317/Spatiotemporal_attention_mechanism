from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO
from python_scripts.PPO.PPO_PPOnet_attention7_base import LinearReplacementAblationActorCriticBase


class ActorCritic(LinearReplacementAblationActorCriticBase):
    replace_image_spatial = True
    replace_state_spatial = True
    replace_image_temporal = True
    replace_state_temporal = True
