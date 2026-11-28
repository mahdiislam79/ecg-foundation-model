"""Encoders exactly as defined in the original notebooks (notebooks/original/*.ipynb).

All runs saved the downstream encoder under the checkpoint key "backbone":
  simclr_ecg / simclr_ecg2 : model.backbone          (ResNet1d)
  dino_ecg                 : teacher.backbone        (ResNet1d)
  clip_ecg                 : model.sig_enc           (ResNet1d)
  jepa_ecg                 : target_encoder          (ViT1d; downstream repr = token mean)
"""
import os

import torch
from torch import nn

N_LEADS, SIG_LEN = 12, 1000


class BasicBlock1d(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + idt)


class ResNet1d(nn.Module):
    """ResNet-18 layout, 1D, kernel 7. (B,12,1000) -> (B,512)."""

    def __init__(self, in_ch=N_LEADS, width=64, emb_dim=512):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, width, 15, 2, 7, bias=False), nn.BatchNorm1d(width),
                                  nn.ReLU(inplace=True), nn.MaxPool1d(3, 2, 1))
        blocks, cin = [], width
        for cout, stride in zip([width, width * 2, width * 4, emb_dim], [1, 2, 2, 2]):
            blocks += [BasicBlock1d(cin, cout, stride), BasicBlock1d(cout, cout, 1)]
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = emb_dim

    def forward(self, x, return_map=False):
        f = self.blocks(self.stem(x))
        return f if return_map else f.mean(-1)


class PatchEmbed1d(nn.Module):
    def __init__(self, in_ch=N_LEADS, dim=384, patch=20, n_tokens=50):
        super().__init__()
        self.proj = nn.Conv1d(in_ch, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        return self.proj(x).transpose(1, 2) + self.pos


class ViT1d(nn.Module):
    """I-JEPA encoder from jepa_ecg.ipynb (dim 384, depth 6, heads 6, mlp 4, 50 tokens of 0.2 s)."""

    def __init__(self, dim=384, depth=6, heads=6, mlp_ratio=4):
        super().__init__()
        self.patch = PatchEmbed1d(dim=dim)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * mlp_ratio,
                                           activation="gelu", batch_first=True, norm_first=True, dropout=0.0)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.out_dim = dim

    def forward(self, x=None, tokens=None):
        t = self.patch(x) if tokens is None else tokens
        return self.norm(self.blocks(t))


class PooledViT(nn.Module):
    """Downstream view of the JEPA target encoder: average-pool the tokens (I-JEPA App. A.1)."""

    def __init__(self, vit):
        super().__init__()
        self.vit, self.out_dim = vit, vit.out_dim

    def forward(self, x):
        return self.vit(x).mean(1)


def build(kind):
    if kind == "resnet1d":
        return ResNet1d()
    if kind == "vit1d":
        return PooledViT(ViT1d())
    raise ValueError(kind)


def load_encoder(kind, ckpt=None, device="cpu", seed=0):
    """kind in {resnet1d, vit1d}. ckpt=None -> random init (control)."""
    torch.manual_seed(seed)
    enc = build(kind)
    info = {"epoch": None}
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = ck["backbone"] if "backbone" in ck else ck
        target = enc.vit if kind == "vit1d" else enc
        missing = target.load_state_dict(sd, strict=True)
        info = {"epoch": ck.get("epoch"), "load": str(missing)}
    return enc.to(device).eval(), info


# ----------------------------------------------------------------------------- ECGFounder
def load_ecgfounder(repo, ckpt, device="cpu"):
    """Frozen ECGFounder (Li et al., NEJM AI 2025) -> 1024-d features, as in simclr_ecgfounder.ipynb."""
    import sys
    sys.path.insert(0, repo)
    from net1d import Net1D  # noqa: E402  (their file, github.com/PKUDigitalHealth/ECGFounder)
    m = Net1D(in_channels=12, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
              m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
              verbose=False, use_bn=False, use_do=False, n_classes=150)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.dense = nn.Identity()
    m.out_dim = 1024
    return m.to(device).eval()
