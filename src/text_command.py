"""
text_command.py -- text to structured command [vx, vy, wz].

Architecture (DMLoco-style alignment):
    frozen bge-base-zh (768-d)
      -> 2-layer MLP (768 -> 256 -> 3)
      -> tanh + rescale -> [vx, vy, wz]
    objective: MSE(pred, cmd)

The tanh is required. Without it the network extrapolates out-of-range values
such as vy = -2.9 on unseen phrasing. DMLoco outputs a gait one-hot, which is
bounded by construction and therefore hides this failure mode.
"""
import numpy as np
import torch
import torch.nn as nn

from . import config as C


class CmdMLP(nn.Module):
    """语言 → cmd 的 2 层 MLP（输出直接是结构化指令）"""

    def __init__(self, in_dim: int = 768, hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, emb):
        raw = torch.tanh(self.mlp(emb))
        vx = (raw[:, 0] * 0.5 + 0.5) * C.VX_MAX
        vy = raw[:, 1] * C.VY_MAX
        wz = raw[:, 2] * C.WZ_MAX
        return torch.stack([vx, vy, wz], -1)


class TextEncoder:
    """冻结的 bge 编码器"""

    def __init__(self, path: str = None, device: str = None):
        from transformers import AutoTokenizer, AutoModel
        path = path or C.BGE_BASE
        device = device or C.DEVICE
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(device).eval()

    @torch.no_grad()
    def encode(self, texts, batch: int = 64):
        """文本列表 → (N, dim) L2 归一化嵌入"""
        import torch.nn.functional as F
        out = []
        for i in range(0, len(texts), batch):
            inp = self.tok(texts[i:i + batch], padding=True, truncation=True,
                           max_length=64, return_tensors="pt").to(self.device)
            e = self.model(**inp).last_hidden_state[:, 0]   # [CLS]
            out.append(F.normalize(e, dim=-1).cpu())
        return torch.cat(out, 0)


class TextToCmd:
    """完整推理封装：文本 → cmd"""

    def __init__(self, ckpt: str = None, encoder: TextEncoder = None,
                 device: str = None):
        self.device = device or C.DEVICE
        self.enc = encoder or TextEncoder(device=self.device)
        self.net = CmdMLP(in_dim=self.enc.model.config.hidden_size).to(
            self.device).eval()
        if ckpt:
            ck = torch.load(ckpt, map_location=self.device)
            self.net.load_state_dict(
                ck["model"] if "model" in ck else ck)

    @torch.no_grad()
    def __call__(self, text: str):
        e = self.enc.encode([text]).to(self.device)
        return self.net(e)[0].cpu().numpy().astype(np.float32)
