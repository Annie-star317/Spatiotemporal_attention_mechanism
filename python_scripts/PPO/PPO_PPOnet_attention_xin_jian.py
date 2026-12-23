import sys
sys.path.insert(0, r'D:\\PPONEW\Spatiotemporal_attention_mechanism-master\\python_scripts\\PPO')
from collections import deque
import gc  # 移到文件顶部，避免重复导入
import random  # 用于ReplayBuffer的sample方法
import math
import numpy as np
from copy import deepcopy
from torch.utils.data import DataLoader, TensorDataset
import torch
import torch.nn.functional as F
from python_scripts.Project_config import device
import csv
import os
import sys
import torch
import torch.nn as nn
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        # 使用deque的maxlen参数，当添加新元素且超出容量时，自动移除最旧的元素
        self.buffer = deque(maxlen=capacity)
        
    def push(self, transition_dict):
        # 直接添加，deque会自动处理容量限制
        self.buffer.append(transition_dict)
        
    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return list(self.buffer)  # 如果缓冲区数据不足，返回所有数据
        return random.sample(list(self.buffer), batch_size)
        
    def clear(self):
        self.buffer.clear()
        
    def __len__(self):
        return len(self.buffer)


# 决策层
class DecisionLayer(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, output_dim=1):
        super().__init__()
        self.node_fc1 = nn.Linear(input_dim, hidden_dim)
        self.node_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.decision_fc = nn.Linear(hidden_dim, output_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)   # 保留第一个 LayerNorm
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.relu(self.node_fc1(x))
        x = self.dropout(x)
        x = self.relu(self.node_fc2(x))
        x = self.norm1(x)          # 仅一次归一化
        logits = self.decision_fc(x)
        logits = logits.squeeze(-1)
        return logits


# =====================================================================
# CloFormer 核心模块（1D 化，纯 torch 实现，无 timm/efficientnet 依赖）
# 参考: Rethinking Local Perception in Lightweight Vision Transformer
# =====================================================================
class AttnMap(nn.Module):
    """Conv1d + SiLU + Conv1d，用于生成 context-aware 权重。"""

    def __init__(self, dim):
        super().__init__()
        self.act_block = nn.Sequential(
            nn.Conv1d(dim, dim, 1),
            nn.SiLU(),
            nn.Conv1d(dim, dim, 1),
        )

    def forward(self, x):
        return self.act_block(x)


class CloAttention1D(nn.Module):
    """1D 化 CloFormer EfficientAttention。

    高频分支: AttnConv —— 用共享卷积聚合局部信息 + context-aware 权重增强。
    低频分支: 标准 softmax 全局注意力（window_size=1 时不降采样）。
    输入/输出: (B, C, T)。
    """

    def __init__(self, dim, num_heads, group_split, kernel_sizes, window_size=1,
                 attn_drop=0.0, proj_drop=0.0, qkv_bias=True):
        super().__init__()
        assert sum(group_split) == num_heads
        assert len(kernel_sizes) + 1 == len(group_split)
        self.dim = dim
        self.num_heads = num_heads
        self.dim_head = dim // num_heads
        self.scalor = self.dim_head ** -0.5
        self.kernel_sizes = kernel_sizes
        self.window_size = window_size
        self.group_split = group_split

        convs = []
        act_blocks = []
        qkvs = []
        for i in range(len(kernel_sizes)):
            kernel_size = kernel_sizes[i]
            group_head = group_split[i]
            if group_head == 0:
                continue
            convs.append(nn.Conv1d(3 * self.dim_head * group_head,
                                   3 * self.dim_head * group_head,
                                   kernel_size, 1, kernel_size // 2,
                                   groups=3 * self.dim_head * group_head))
            act_blocks.append(AttnMap(self.dim_head * group_head))
            qkvs.append(nn.Conv1d(dim, 3 * group_head * self.dim_head, 1, bias=qkv_bias))

        if group_split[-1] != 0:
            self.global_q = nn.Conv1d(dim, group_split[-1] * self.dim_head, 1, bias=qkv_bias)
            self.global_kv = nn.Conv1d(dim, group_split[-1] * self.dim_head * 2, 1, bias=qkv_bias)
            self.avgpool = nn.AvgPool1d(window_size, window_size) if window_size != 1 else nn.Identity()

        self.convs = nn.ModuleList(convs)
        self.act_blocks = nn.ModuleList(act_blocks)
        self.qkvs = nn.ModuleList(qkvs)
        self.proj = nn.Conv1d(dim, dim, 1, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def high_fre_attention(self, x, to_qkv, mixer, attn_block):
        b, c, t = x.size()
        qkv = to_qkv(x)
        qkv = mixer(qkv).reshape(b, 3, -1, t).transpose(0, 1).contiguous()
        q, k, v = qkv
        attn = attn_block(q.mul(k)).mul(self.scalor)
        attn = self.attn_drop(torch.tanh(attn))
        res = attn.mul(v)
        return res

    def low_fre_attention(self, x, to_q, to_kv, avgpool):
        b, c, t = x.size()
        q = to_q(x).reshape(b, -1, self.dim_head, t).transpose(-1, -2).contiguous()
        kv = avgpool(x)
        t_pooled = kv.shape[-1]
        kv = to_kv(kv).view(b, 2, -1, self.dim_head, t_pooled).permute(1, 0, 2, 4, 3).contiguous()
        k, v = kv
        attn = self.scalor * q @ k.transpose(-1, -2)
        attn = self.attn_drop(attn.softmax(dim=-1))
        res = attn @ v
        res = res.transpose(2, 3).reshape(b, -1, t).contiguous()
        return res

    def forward(self, x):
        res = []
        for i in range(len(self.kernel_sizes)):
            if self.group_split[i] == 0:
                continue
            res.append(self.high_fre_attention(x, self.qkvs[i], self.convs[i], self.act_blocks[i]))
        if self.group_split[-1] != 0:
            res.append(self.low_fre_attention(x, self.global_q, self.global_kv, self.avgpool))
        return self.proj_drop(self.proj(torch.cat(res, dim=1)))


class CloFFN(nn.Module):
    """1D 化 CloFormer ConvFFN（1x1 conv + GELU + depthwise conv + 1x1 conv）。"""

    def __init__(self, in_channels, hidden_channels, kernel_size, out_channels,
                 act_layer=nn.GELU, drop_out=0.0):
        super().__init__()
        self.fc1 = nn.Conv1d(in_channels, hidden_channels, 1)
        self.act = act_layer()
        self.dwconv = nn.Conv1d(hidden_channels, hidden_channels, kernel_size, 1,
                                kernel_size // 2, groups=hidden_channels)
        self.fc2 = nn.Conv1d(hidden_channels, out_channels, 1)
        self.drop = nn.Dropout(drop_out)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dwconv(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ActorCritic(nn.Module):
    def __init__(self, act_dim):
        super().__init__()
        self.device = device
        print("=" * 60)
        print("[CloFormer] 新代码 ActorCritic 已加载 (xin_jian + CloFormer)")
        print("=" * 60)
        from collections import deque
        self.buffer_img = deque(maxlen=20)
        self.buffer_state = deque(maxlen=20)

        # ---------- 时序注意力（CloFormer AttnConv，替换原 Conv1d）----------
        self.clo_img_attn = CloAttention1D(dim=128, num_heads=4, group_split=[2, 2],
                                           kernel_sizes=[3], window_size=1)
        self.clo_state_attn = CloAttention1D(dim=128, num_heads=4, group_split=[2, 2],
                                             kernel_sizes=[3], window_size=1)

        # ---------- 图像卷积（共用，无CBAM）----------
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(64)

        self.flatten = nn.Flatten()
        # 分支1：用于空间特征（processed）
        self.fc1 = nn.Linear(64 * 32 * 32, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        # 分支2：用于时序buffer（raw，结构相同）
        self.fc_raw1 = nn.Linear(64 * 32 * 32, 512)
        self.fc_raw2 = nn.Linear(512, 256)
        self.fc_raw3 = nn.Linear(256, 128)

        # ---------- 状态原始投影（4 -> 128）----------
        self.fc_state_raw1 = nn.Linear(4, 64)
        self.fc_state_raw2 = nn.Linear(64, 128)

        # ---------- 融合层（CloFormer ConvFFN，替换原 Linear）----------
        self.clo_fusion = CloFFN(in_channels=256, hidden_channels=512, kernel_size=3,
                                 out_channels=512)

        # ---------- 输出头（actor-critic）----------
        self.critic = nn.Linear(512, 1)
        self.mu_layer = nn.Linear(512, act_dim)
        self.log_std_layer = nn.Linear(512, act_dim)
        self.log_std_min = -20
        self.log_std_max = 2
        nn.init.constant_(self.log_std_layer.weight, 0.0)
        nn.init.constant_(self.log_std_layer.bias, -1.0)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)


    # --------------------------
    # Buffer utils
    # --------------------------
    def update_buffer_img(self, feature: torch.Tensor):
        """
        feature: [1,1,128] or [B,1,128] -> we store per-sample [1,1,128]
        """
        if isinstance(feature, torch.Tensor):
            # keep CPU detached copy
            f = feature.detach().cpu()
            # if batch, iterate and store each sample separately
            if f.dim() == 3 and f.shape[0] > 1:
                for i in range(f.shape[0]):
                    self.buffer_img.append(f[i:i+1].clone())
            else:
                self.buffer_img.append(f.clone())
        else:
            raise TypeError("update_buffer_img expects torch.Tensor")

    def update_buffer_state(self, feature: torch.Tensor):
        """
        feature: [1,1,128] or [B,1,128] -> store per-sample
        """
        if isinstance(feature, torch.Tensor):
            f = feature.detach().cpu()
            if f.dim() == 3 and f.shape[0] > 1:
                for i in range(f.shape[0]):
                    self.buffer_state.append(f[i:i+1].clone())
            else:
                self.buffer_state.append(f.clone())
        else:
            raise TypeError("update_buffer_state expects torch.Tensor")

    def reset_buffer(self):
        self.buffer_img.clear()
        self.buffer_state.clear()

    # --------------------------
    # Internal helper: make sure img and state shapes are normalized
    # --------------------------
    def _normalize_inputs(self, img, state):
        """
        Ensure img -> Tensor with shape (N,1,H,W)
               state -> Tensor with shape (N, state_dim)
        Accepts numpy / torch / list
        """
        # img
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(np.asarray(img)).float()
        # Accept dims: (H,W), (C,H,W), (N,H,W), (N,C,H,W)
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        elif img.dim() == 3:
            # ambiguous: treat as (N,H,W) if first dim != small channel count
            c0 = img.size(0)
            if c0 == 1:
                img = img.unsqueeze(0)  # (1,1,H,W)
            elif c0 == 3:
                # if RGB, convert to grayscale
                img = img.mean(dim=0, keepdim=True).unsqueeze(0)
            else:
                # assume (N,H,W)
                img = img.unsqueeze(1)  # (N,1,H,W)
        elif img.dim() == 4:
            N, C, H, W = img.shape
            if C != 1:
                img = img.mean(dim=1, keepdim=True)  # (N,1,H,W)
        else:
            raise ValueError(f"Unsupported img dims: {img.shape}")

        # state
        if isinstance(state, list) or isinstance(state, np.ndarray):
            st_t = torch.from_numpy(np.asarray(state)).float()
        elif isinstance(state, torch.Tensor):
            st_t = state.float()
        else:
            st_t = torch.tensor(state, dtype=torch.float32)
        if st_t.dim() == 1:
            st_t = st_t.unsqueeze(0)  # (1, state_dim)

        # move to device
        img = img.to(self.device)
        st_t = st_t.to(self.device)
        return img, st_t

    # --------------------------
    # helper to prepare temporal sequence tensors
    # --------------------------
    def _stack_buffer(self, buffer_deque):
        """
        Return stacked sequence of buffered features on device.
        buffer_deque elements are CPU tensors [1, C, D] -> returns Tensor [T, C, D] on device
        """
        if len(buffer_deque) == 0:
            return None
        seq = torch.cat(list(buffer_deque), dim=0)  # [T, C, D] on CPU
        return seq.to(self.device)

    # --------------------------
    # forward: returns (mu, sigma, value)
    # --------------------------
    def forward(self, img, state):
        # 1. 输入规范化
        img, st_t = self._normalize_inputs(img, state)
        batch_size = img.shape[0]

        # ========== 图像原始特征（用于时序 buffer）==========
        r = self.conv1(img)
        r = self.bn1(r); r = self.relu(r); r = self.dropout(r)
        r = self.conv2(r)
        r = self.bn2(r); r = self.relu(r); r = self.dropout(r)
        r = self.conv3(r)
        r = self.bn3(r); r = self.relu(r); r = self.dropout(r)
        r = self.conv4(r)
        r = self.bn4(r); r = self.relu(r); r = self.dropout(r)
        r_flat = self.flatten(r)
        r_fc = self.relu(self.fc_raw1(r_flat))
        r_fc = self.relu(self.fc_raw2(r_fc))
        r_fc = self.relu(self.fc_raw3(r_fc))          # [B,128]
        img_raw = r_fc.unsqueeze(1)                   # [B,1,128]

        # ========== 状态原始特征 ==========
        state_raw = self.relu(self.fc_state_raw1(st_t))
        state_raw = self.relu(self.fc_state_raw2(state_raw))
        state_raw = state_raw.unsqueeze(1)            # [B,1,128]

        # ========== 更新 buffer（只存第一个样本）==========
        if batch_size >= 1:
            self.update_buffer_img(img_raw[0:1])
            self.update_buffer_state(state_raw[0:1])

        # ========== 时序注意力（CloFormer AttnConv）==========
        seq_imgs = self._stack_buffer(self.buffer_img)      # [T,1,128] or None
        if seq_imgs is not None and seq_imgs.shape[0] > 2:
            x_img = seq_imgs.squeeze(1).permute(1, 0).unsqueeze(0)  # [1, 128, T]
            x_img = self.clo_img_attn(x_img)                        # [1, 128, T]
            temporal_img_out = x_img.permute(0, 2, 1)[:, -1:, :]    # [1, 1, 128]
            if batch_size > 1:
                temporal_img_out = temporal_img_out.repeat(batch_size, 1, 1)
        else:
            temporal_img_out = img_raw

        seq_states = self._stack_buffer(self.buffer_state)   # [T,1,128] or None
        if seq_states is not None and seq_states.shape[0] > 2:
            x_state = seq_states.squeeze(1).permute(1, 0).unsqueeze(0)  # [1, 128, T]
            x_state = self.clo_state_attn(x_state)                      # [1, 128, T]
            temporal_state_out = x_state.permute(0, 2, 1)[:, -1:, :]    # [1, 1, 128]
            if batch_size > 1:
                temporal_state_out = temporal_state_out.repeat(batch_size, 1, 1)
        else:
            temporal_state_out = state_raw

        # ========== 融合（CloFormer ConvFFN）==========
        fused = torch.cat([temporal_img_out, temporal_state_out], dim=-1)  # [B,1,256]
        fused = fused.permute(0, 2, 1)                                     # [B,256,1]
        fused = self.clo_fusion(fused)                                     # [B,512,1]
        fused = fused.permute(0, 2, 1)                                     # [B,1,512]
        pooled = fused.mean(dim=1)                                         # [B,512]

        # ========== 动作与价值输出 ==========
        mu = self.mu_layer(pooled)
        raw_log_std = self.log_std_layer(pooled)
        raw_log_std = torch.clamp(raw_log_std, min=self.log_std_min*2, max=self.log_std_max*2)
        sigma = F.softplus(raw_log_std) + 1e-6
        value = self.critic(pooled)

        # 防御性清理
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
        sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=1e-6)
        value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)

        # 可选：写 CSV 日志（保留原逻辑）
        try:
            csv_file_path = 'F:\\project_Spatiotemporal_attention_mechanism\\python_scripts\\PPO\\PPO_PPOnet_attention_new.csv'
            with open(csv_file_path, mode="a", newline="") as file:
                writer2 = csv.writer(file)
                writer2.writerow([mu.detach().cpu().numpy().tolist(),
                                sigma.detach().cpu().numpy().tolist(),
                                value.detach().cpu().numpy().tolist()])
        except Exception:
            pass

        return mu, sigma, value
        
class PPO:
    def __init__(self, policy: torch.nn.Module, act_dim: int,
                 lr=1e-4, clip_ratio=0.2, update_epochs=10, minibatch_size=64,
                 gamma=0.99, lam=0.95, entropy_coef=0.2, value_coef=0.5,  # 增加默认entropy_coef到0.2
                 max_grad_norm=0.5, device=device):
        """
        :param policy: ActorCritic 网络（新策略），必须返回 mu, sigma, value
        :param act_dim: 动作维度（标量动作取 1）
        """
        self.device = device
        self.policy = policy.to(self.device)
        # policy_old 用于保存收集数据时的旧策略
        self.policy_old = type(policy)(act_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.act_dim = act_dim

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.clip_ratio = clip_ratio
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.gamma = gamma
        self.lam = lam
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        # on-policy buffer (trajectory buffer). 每次 update 前会收集若干 step 的数据
        self.reset_buffer()

    def get_current_sigma(self):
        """
        返回当前策略（policy）估计的动作标准差的标量近似值，供日志使用。
        由于 policy.log_std_layer 是一个 Linear 层，我们使用其 bias 的平均作为近似。
        这个方法不会影响训练，仅用于监控。
        """
        with torch.no_grad():
            layer = getattr(self.policy, 'log_std_layer', None)
            if layer is None:
                return 1.0
            # 计算 softplus(s) 真实 sigma 约计
            if hasattr(layer, 'bias') and layer.bias is not None:
                return float(F.softplus(layer.bias.data).mean().cpu().item())
            if hasattr(layer, 'weight'):
                return float(F.softplus(layer.weight.data).mean().cpu().item())
            return 1.0


    def reset_buffer(self):
        """清空 on-policy buffer（必须在 episode 开始或 update 后调用以避免跨回合污染）"""
        self.buf_obs_img = []        # list of np arrays or tensors (H,W) or (1,H,W)
        self.buf_obs_state = []
        self.buf_actions = []
        self.buf_logp = []           # old log probs (来自 policy_old) — 存为标量张量
        self.buf_rewards = []
        self.buf_vals = []           # value estimates from policy_old at time of collection
        self.buf_dones = []
        self.path_start_idx = 0
        # Also clear computed returns / advantages if present to keep invariants:
        # After reset, buf_ret / buf_adv must match buf_rewards length (both zero).
        if hasattr(self, 'buf_adv'):
            self.buf_adv = []
        if hasattr(self, 'buf_ret'):
            self.buf_ret = []

    # ---------- utilities for tanh-squashed gaussian ----------
    @staticmethod
    def atanh(x):
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def gaussian_logprob_raw(self, mu, std, raw_action):
        """计算 Normal(mu,std) 对 raw_action 的 log_prob（不含 tanh Jacobian）"""
        var = std.pow(2)
        log_scale = std.log()
        return -0.5 * (((raw_action - mu) ** 2) / var + 2 * log_scale + math.log(2 * math.pi))

    def log_prob_tanh_action(self, mu, std, action):
        """
        Safe tanh-squash log-prob implementation.
        Includes:
        - nan/inf sanitization
        - stable atanh
        - stable log-Jacobian
        - clamped std
        """

        # ---------------------------------------
        # 1. Sanitize inputs (avoid NaN propagation)
        # ---------------------------------------
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
        std = torch.nan_to_num(std, nan=1e-3, posinf=1e6, neginf=1e-6)
        action = torch.nan_to_num(action, nan=0.0, posinf=0.999999, neginf=-0.999999)
        
        # clamp std for stability
        std = torch.clamp(std, 1e-6, 1e3)

        # ---------------------------------------
        # 2. Atanh (invert tanh) in a numerically stable way
        # ---------------------------------------
        # avoid atanh exploding at ±1:
        eps = 1e-6
        clipped = action.clamp(-1 + eps, 1 - eps)

        # correct definition of atanh:
        # atanh(x) = 0.5 * log((1+x)/(1-x))
        raw = 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))

        # ---------------------------------------
        # 3. Normal distribution for raw
        # ---------------------------------------
        try:
            normal = torch.distributions.Normal(mu, std)
        except Exception as e:
            print("\n[ERROR] Normal() creation failed in log_prob_tanh_action")
            print("  mu min/mean/max:", mu.min().item(), mu.mean().item(), mu.max().item())
            print("  std min/mean/max:", std.min().item(), std.mean().item(), std.max().item())
            raise

        logp_raw = normal.log_prob(raw)  # shape: [B, act_dim]

        # ---------------------------------------
        # 4. Tanh squash adjustment:
        #    logp = logp_raw - log(1 - tanh(raw)^2)
        # ---------------------------------------
        # ensure Jacobian is safe: 1 - clipped^2 ∈ (0,1)
        jacobian = 1 - clipped.pow(2) + 1e-6
        logp = logp_raw - torch.log(jacobian)

        # ---------------------------------------
        # 5. Final logp: sum over action dim
        # ---------------------------------------
        logp = logp.sum(dim=-1, keepdim=True)

        # ---------------------------------------
        # 6. Last safety layer (avoid NaN going out)
        # ---------------------------------------
        logp = torch.nan_to_num(logp, nan=0.0, posinf=-50.0, neginf=-50.0)

        return logp



    # ---------- data collection API ----------
    def choose_action(self, obs_img, obs_state, deterministic=False):
        """Convert input -> run policy_old -> sample/logp/value -> return numpy scalars."""
        # convert inputs to tensors
        if isinstance(obs_img, np.ndarray):
            img_t = torch.from_numpy(obs_img)
        else:
            img_t = obs_img

        if isinstance(obs_state, np.ndarray):
            st_t = torch.from_numpy(obs_state)
        elif isinstance(obs_state, list):
            st_t = torch.tensor(obs_state, dtype=torch.float32)
        else:
            st_t = obs_state

        # ensure dims
        if img_t.dim() == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        elif img_t.dim() == 3:
            img_t = img_t.unsqueeze(0)               # (1,C,H,W)
        if st_t.dim() == 1:
            st_t = st_t.unsqueeze(0)

        img_t = img_t.float().to(self.device)
        st_t = st_t.float().to(self.device)

        with torch.no_grad():
            mu, sigma, value = self.policy_old(img_t, st_t)

            # sanitize outputs
            mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
            sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=1e-6)
            sigma = torch.clamp(sigma, min=1e-6, max=1e6)

            if deterministic:
                raw = mu
            else:
                dist = torch.distributions.Normal(mu, sigma)
                raw = dist.rsample()

            action_raw = torch.tanh(raw)  # in [-1, 1]
            action = 0.5 * action_raw      # scale to [-0.5, 0.5] for env constraints
            logp = self.log_prob_tanh_action(mu, sigma, action_raw)

            action_np = action.cpu().numpy().squeeze()
            logp_f = float(logp.cpu().numpy().squeeze())
            value_f = float(value.cpu().numpy().squeeze())

        return action_np, logp_f, value_f



    def store_transition_catch(self, obs_img, obs_state, action, logp, reward, value, done):
        """
        存储一步交互数据到 buffer。
        """

        # ---------- obs_img ----------
        if isinstance(obs_img, np.ndarray):
            img_t = torch.from_numpy(obs_img).float()
        elif isinstance(obs_img, torch.Tensor):
            img_t = obs_img.detach().cpu().float()
        else:
            raise TypeError(f"obs_img type invalid: {type(obs_img)}")

        # ---------- obs_state ----------
        if isinstance(obs_state, list):
            st_t = torch.tensor(obs_state, dtype=torch.float32)
        elif isinstance(obs_state, np.ndarray):
            st_t = torch.from_numpy(obs_state).float()
        elif isinstance(obs_state, torch.Tensor):
            st_t = obs_state.detach().cpu().float()
        else:
            raise TypeError(f"obs_state type invalid: {type(obs_state)}")

        # ---------- action ----------
        if isinstance(action, np.ndarray):
            a_t = torch.from_numpy(action).float()
        elif isinstance(action, torch.Tensor):
            a_t = action.detach().cpu().float()
        elif isinstance(action, (float, int, np.floating, np.integer)):
            a_t = torch.tensor([float(action)], dtype=torch.float32)
        else:
            raise TypeError(f"action type invalid: {type(action)}")

        # normalize action shape to (act_dim,) or scalar (1)
        if a_t.ndim == 0:
            a_t = a_t.unsqueeze(0)

        # ---------- store ----------
        self.buf_obs_img.append(img_t.clone())
        self.buf_obs_state.append(st_t.clone())
        self.buf_actions.append(a_t.clone())

        self.buf_logp.append(float(logp))
        self.buf_rewards.append(float(reward))
        self.buf_vals.append(float(value))
        self.buf_dones.append(bool(done))


    # ---------- finish path and GAE ----------
    def finish_path(self, last_value=0.0):
        """
        当一个 episode 结束或在中间截断要计算 returns/advantages 时调用。
        通过对当前 buffer 中从 path_start_idx 开始到末尾的段计算 GAE，并把 computed returns & advantages 存回 buffer。
        last_value: 如果不是终止（done==False），由当前策略估计的 next value；否则为 0。
        """
        path_slice = slice(self.path_start_idx, len(self.buf_rewards))
        rewards = np.array(self.buf_rewards[path_slice], dtype=np.float32)
        values = np.array(self.buf_vals[path_slice], dtype=np.float32)
        dones = np.array(self.buf_dones[path_slice], dtype=np.bool_)

        # append last_value to values for delta computation
        values_extended = np.append(values, last_value)
        
        # GAE
        advantages = np.zeros_like(rewards)
        lastgaelam = 0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * values_extended[t + 1] * nonterminal - values_extended[t]
            lastgaelam = delta + self.gamma * self.lam * nonterminal * lastgaelam
            advantages[t] = lastgaelam

        returns = advantages + values

        # store as lists aligned with buffer
        # we will attach advantage & returns arrays to lists parallel to buf_rewards
        if not hasattr(self, 'buf_adv'):
            self.buf_adv = []
            self.buf_ret = []
        # extend with computed ones
        self.buf_adv.extend(advantages.tolist())
        self.buf_ret.extend(returns.tolist())

        # move path start
        self.path_start_idx = len(self.buf_rewards)
            
    # ---------- main update (PPO) ----------
    def learn(self):
        """
        对当前收集到的 on-policy 数据执行 PPO 更新。
        要求在调用前已对所有正在进行的 episode 调用 finish_path(last_value)（对未终止 episode 提供 bootstrap value）。
        """
        # collect all data as tensors
        n = len(self.buf_rewards)
        if n == 0:
            return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0)

        # ensure advantages and returns exist for all steps
        assert hasattr(self, 'buf_adv') and len(self.buf_adv) == n, "Must call finish_path for all trajectories before update()"

        # stack tensors and move to device
        obs_imgs = torch.stack([t.float() for t in self.buf_obs_img]).to(self.device)
        obs_states = torch.stack([t.float() for t in self.buf_obs_state]).to(self.device)
        actions = torch.stack([t.float() for t in self.buf_actions]).to(self.device)
        old_logp = torch.tensor(self.buf_logp, dtype=torch.float32, device=self.device)
        returns = torch.tensor(self.buf_ret, dtype=torch.float32, device=self.device)
        raw_advantages = torch.tensor(self.buf_adv, dtype=torch.float32, device=self.device)

        # 对 actor 保留一部分 advantage 的原始尺度信息。
        # 纯标准化会把不同 update 之间的策略改进强度压到近似同一量级，
        # 导致 policy_loss 长期围绕极小值波动，不利于观察真实变化。
        adv_mean = raw_advantages.mean()
        adv_std = raw_advantages.std(unbiased=False)
        advantages = (raw_advantages - adv_mean) / (adv_std + 1e-8)
        adv_scale = torch.clamp(adv_std.detach(), min=0.5, max=10.0)
        actor_advantages = advantages * adv_scale

        # --- Enhanced safety checks: skip update if returns/advantages contain NaN/Inf or are extreme ---
        try:
            if (not torch.isfinite(returns).all()) or (not torch.isfinite(raw_advantages).all()) or (not torch.isfinite(actor_advantages).all()):
                print("[PPO.learn] Skipping update: returns/advantages contain NaN/Inf")
                return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0, log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)
            # 放宽阈值，从1e4提高到1e5，允许更多正常更新
            if returns.abs().max() > 1e5 or raw_advantages.abs().max() > 1e5 or actor_advantages.abs().max() > 1e5:
                print(
                    f"[PPO.learn] Skipping update: returns/advantages too large "
                    f"(returns_max={returns.abs().max().item():.2f}, raw_adv_max={raw_advantages.abs().max().item():.2f}, "
                    f"actor_adv_max={actor_advantages.abs().max().item():.2f})"
                )
                return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0, log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)
        except Exception as e:
            # If any unexpected error during safety checks, skip update
            print(f"[PPO.learn] Safety check error: {e}, skipping update.")
            return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0, log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)

        dataset = TensorDataset(obs_imgs, obs_states, actions, old_logp, returns, actor_advantages)
        dataloader = DataLoader(dataset, batch_size=self.minibatch_size, shuffle=True)

        # --- [新增] 在开始更新前保存 policy 备份，用于异常时回滚 ---
        from copy import deepcopy
        policy_backup = deepcopy(self.policy.state_dict())

        # update policy_old to current policy params BEFORE updating? No: PPO uses old policy stored at data collection time.
        # policy_old was saved when collecting data (we must ensure that before collecting we called policy_old.load_state_dict(policy.state_dict()))
        # We'll perform K epochs of SGD on the collected dataset
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        iters = 0

        for epoch in range(self.update_epochs):
            for batch in dataloader:
                b_imgs, b_states, b_actions, b_old_logp, b_returns, b_adv = [x.to(self.device) for x in batch]

                # 保证 logp 和 advantage 在计算比值时拥有匹配的形状 [B, 1]，
                # 否则广播会把每个样本同批次其它样本混在一起，导致 policy_loss 恒为 0。
                if b_old_logp.dim() == 1:
                    b_old_logp = b_old_logp.unsqueeze(-1)
                if b_adv.dim() == 1:
                    b_adv = b_adv.unsqueeze(-1)

                # new policy evaluation
                mu, sigma, value_pred = self.policy(b_imgs, b_states)  # shapes: [B,act_dim], [B,act_dim], [B,1]
                sigma = torch.clamp(sigma, 1e-6, 1e6)
                # compute new log prob for given (tanh-ed) actions
                # ---------- debug & defensive checks before computing logp ----------
                # b_imgs, b_states, b_actions, mu, sigma are tensors in shapes you expect
                # Print shapes and some stats if NaN or Inf detected
                if torch.isnan(mu).any() or torch.isinf(mu).any() or torch.isnan(sigma).any() or torch.isinf(sigma).any():
                    print("[PPO::learn] Detected NaN/Inf in policy outputs BEFORE computing logp.")
                    print(" mu stats: nan_any=%s, inf_any=%s, min/mean/max: %s/%s/%s" % (
                        torch.isnan(mu).any().item(), torch.isinf(mu).any().item(),
                        None if mu.numel()==0 else mu.min().item(), None if mu.numel()==0 else mu.mean().item(), None if mu.numel()==0 else mu.max().item()
                    ))
                    print(" sigma stats: nan_any=%s, inf_any=%s, min/mean/max: %s/%s/%s" % (
                        torch.isnan(sigma).any().item(), torch.isinf(sigma).any().item(),
                        None if sigma.numel()==0 else sigma.min().item(), None if sigma.numel()==0 else sigma.mean().item(), None if sigma.numel()==0 else sigma.max().item()
                    ))
                    # Also inspect inputs
                    print(" b_imgs shape:", getattr(b_imgs, "shape", None))
                    print(" b_states shape:", getattr(b_states, "shape", None))
                    print(" b_actions shape:", getattr(b_actions, "shape", None))
                    # Dump first few entries for mu/sigma
                    print(" mu[0:5]:", mu.view(-1)[:5].detach().cpu().numpy())
                    print(" sigma[0:5]:", sigma.view(-1)[:5].detach().cpu().numpy())
                    # Fallback: sanitize mu/sigma to safe values to allow training to continue
                    mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
                    sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=1e-6)
                    sigma = torch.clamp(sigma, 1e-6, 1e3)

                # 由于 choose_action 里用了 0.5 缩放，计算 logp 时需要还原到 tanh(raw) 的尺度
                new_logp = self.log_prob_tanh_action(mu, sigma, b_actions * 2.0)
                # ratio
                ratio = torch.exp(new_logp - b_old_logp)
                # clipped surrogate
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * b_adv
                policy_loss = -torch.mean(torch.min(surr1, surr2))
                # entropy (for exploration)
                normal = torch.distributions.Normal(mu, sigma)
                # differential entropy of normal: sum(log(sigma) + 0.5*log(2*pi*e))
                ent = normal.entropy().sum(dim=-1).mean()

                # value loss (MSE)
                value_pred = value_pred.view(-1)
                value_loss = F.mse_loss(value_pred, b_returns)

                loss = policy_loss - self.entropy_coef * ent + self.value_coef * value_loss

                # --- [修复] 确保每个 batch 后立即 step 和 zero_grad，防止梯度累积 ---
                self.optimizer.zero_grad()
                loss.backward()
                # gradient clipping
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # --- [增强] 每个 batch 后检查是否有异常，如果有则回滚并跳过整个更新 ---
                try:
                    # 检查是否有 NaN/Inf 在 loss 中，放宽阈值
                    if not torch.isfinite(loss) or loss.abs().item() > 1e4:
                        print(f"[PPO::learn] Detected invalid loss after step: {loss.item():.4f}. Rolling back parameters.")
                        self.policy.load_state_dict(policy_backup)
                        self.policy_old.load_state_dict(policy_backup)
                        return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0,
                                    log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)

                    # 检查参数是否变得无效，放宽阈值
                    for name, param in self.policy.named_parameters():
                        if not torch.isfinite(param).all() or param.abs().max().item() > 1e5:
                            print(f"[PPO::learn] Detected invalid parameter '{name}' max={param.abs().max().item():.4f}. Rolling back parameters.")
                            self.policy.load_state_dict(policy_backup)
                            self.policy_old.load_state_dict(policy_backup)
                            return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0,
                                        log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)
                except Exception as e:
                    print(f"[PPO::learn] Error during safety check: {e}. Rolling back parameters.")
                    self.policy.load_state_dict(policy_backup)
                    self.policy_old.load_state_dict(policy_backup)
                    return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0,
                                log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)

                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += ent.item()
                iters += 1

        # after update, sync policy_old <- policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # 记录 log_std 的均值和梯度范数（如果存在）
        log_std_mean = 0.0
        log_std_grad_norm = 0.0
        mean_sigma = 0.0
        try:
            if hasattr(self.policy, 'log_std_layer'):
                with torch.no_grad():
                    bias = self.policy.log_std_layer.bias
                    log_std_mean = float(bias.mean().cpu().item())
                    mean_sigma = float(torch.exp(bias.mean()).cpu().item())
                # 梯度范数（可能为 None）
                grads = [p.grad.norm().cpu().item() for p in self.policy.log_std_layer.parameters() if p.grad is not None]
                if grads:
                    log_std_grad_norm = float(sum(grads))
        except Exception:
            pass

        # clear buffer
        self.reset_buffer()
        # also drop buf_adv/ret
        if hasattr(self, 'buf_adv'):
            try:
                del self.buf_adv
                del self.buf_ret
            except Exception:
                pass

        return dict(loss=total_loss / max(1, iters),
                    policy_loss=total_policy_loss / max(1, iters),
                    value_loss=total_value_loss / max(1, iters),
                    entropy=total_entropy / max(1, iters),
                    log_std_mean=log_std_mean,
                    log_std_grad_norm=log_std_grad_norm,
                    mean_sigma=mean_sigma)

    # ---------- helper to bootstrap unfinished episode ----------
    def finish_path_with_value(self, last_img, last_state):
        """
        当你在 update 前希望对仍未结束的 episode 做 bootstrap（即不是 done），
        使用当前 policy 计算 last_value 并调用 finish_path(last_value)
        """
        # prepare tensors
        if isinstance(last_img, np.ndarray):
            img_t = torch.tensor(last_img, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            img_t = last_img.to(self.device).unsqueeze(0).float()

        if isinstance(last_state, np.ndarray):
            st_t = torch.tensor(last_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            st_t = last_state.to(self.device).unsqueeze(0).float()

        with torch.no_grad():
            _, _, last_value = self.policy_old(img_t, st_t)
            last_value = float(last_value.cpu().numpy().squeeze())
        self.finish_path(last_value=last_value)

    # ---------- convenience: call at start of data-collection to freeze old policy ----------
    def start_collection(self):
        """
        在开始新一轮数据收集前调用（把 policy 的当前参数 copy 到 policy_old）。
        典型流程：
          ppo.start_collection()
          for t in range(T): interact and store_transition(...)
          for each episode: finish_path(...)  # includes bootstrap for last incomplete traj
          ppo.update()
        """
        self.policy_old.load_state_dict(self.policy.state_dict())
