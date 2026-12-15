"""
policy.py -- flow-matching locomotion policy.

Input : 10 frames x 45-d observation history (450-d)
Output: 12-d continuous action

Flow matching (not DDPM):
    training: x_t = (1-t)*a + t*eps,  v_target = eps - a,  loss = MSE(v, v_target)
    sampling: Euler integration in 4 steps, from noise to action

Four steps suffice because the linear interpolation path is nearly straight,
so the velocity field is nearly constant along it.
"""
import numpy as np
import torch
import torch.nn as nn

from . import config as C


class FlowMLP(nn.Module):
    """极简 Flow Matching 网络（horizon=1，无需 UNet）"""

    def __init__(self, cond_dim: int = C.COND_DIM,
                 act_dim: int = C.ACTION_DIM, h: int = 512):
        super().__init__()
        self.cond_enc = nn.Sequential(
            nn.Linear(cond_dim, 256), nn.SiLU(), nn.Linear(256, 256))
        self.t_emb = nn.Sequential(
            nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.net = nn.Sequential(
            nn.Linear(act_dim + 256 + 64, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, act_dim))

    def forward(self, x, t, cond):
        """预测速度场 v(x_t, t | cond)"""
        c = self.cond_enc(cond)
        te = self.t_emb(t[:, None])
        return self.net(torch.cat([x, c, te], -1))

    @torch.no_grad()
    def sample(self, cond, steps: int = C.FLOW_STEPS):
        """4 步 Euler 积分生成动作"""
        B = cond.shape[0]
        x = torch.randn(B, C.ACTION_DIM, device=cond.device)
        for i in range(steps):
            t = torch.full((B,), 1.0 - i / steps, device=cond.device)
            x = x - (1.0 / steps) * self.forward(x, t, cond)
        return x

    @torch.no_grad()
    def sample_deterministic(self, cond, steps: int = C.FLOW_STEPS,
                             seed: int = 0):
        """固定随机种子的采样（可复现）"""
        B = cond.shape[0]
        g = torch.Generator(device=cond.device).manual_seed(seed)
        x = torch.randn(B, C.ACTION_DIM, device=cond.device, generator=g)
        for i in range(steps):
            t = torch.full((B,), 1.0 - i / steps, device=cond.device)
            x = x - (1.0 / steps) * self.forward(x, t, cond)
        return x


def load_policy(path: str, device: str = None):
    """加载训练好的策略"""
    device = device or C.DEVICE
    ck = torch.load(path, map_location=device)
    model = FlowMLP(cond_dim=ck.get("cond_dim", C.COND_DIM)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def flow_loss(model, action, cond):
    """Flow Matching 训练损失

    action: (B, 12) 真实动作
    cond:   (B, 450) 观测历史
    """
    B = action.shape[0]
    device = action.device
    t = torch.rand(B, device=device)
    eps = torch.randn_like(action)
    x_t = (1 - t)[:, None] * action + t[:, None] * eps
    v_target = eps - action
    v_pred = model(x_t, t, cond)
    return torch.nn.functional.mse_loss(v_pred, v_target)
