"""Task 1 model definitions for inference (training versions are in training/common/models.py)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


class SegGatedDual(nn.Module):
    def __init__(self):
        super().__init__()
        base = torchvision.models.video.r2plus1d_18(weights=None)
        base.fc = nn.Linear(base.fc.in_features, 1)
        self.stem = base.stem
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        self.seg_head = nn.Sequential(
            nn.Conv3d(512, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 1, kernel_size=1),
        )
        self.head = nn.Linear(512, 1)
        self.head.bias.data.fill_(60.0)

    def _backbone(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return x

    def _pool(self, feat_4d):
        seg_logits = self.seg_head(feat_4d)
        attn = torch.sigmoid(seg_logits)
        denom = attn.sum(dim=(2, 3, 4)).clamp_min(1e-3)
        return (feat_4d * attn).sum(dim=(2, 3, 4)) / denom

    def forward(self, xa4, xa2, view_mask):
        pool_a4 = self._pool(self._backbone(xa4))
        pool_a2 = self._pool(self._backbone(xa2))
        w = view_mask.float()
        denom = w.sum(dim=1, keepdim=True).clamp_min(1.0)
        feat = (pool_a4 * w[:, 0:1] + pool_a2 * w[:, 1:2]) / denom
        return self.head(feat).squeeze(-1)


class DualRefiner(nn.Module):
    def __init__(self, dim=512, n_heads=8, K=4, ffn_mult=4, loop_dim=64):
        super().__init__()
        self.K = K; self.n_heads = n_heads; self.hd = dim // n_heads
        self.scale = self.hd ** -0.5; self.loop_dim = min(loop_dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * ffn_mult), nn.GELU(),
                                 nn.Linear(dim * ffn_mult, dim))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.lti = nn.Parameter(torch.zeros(1))

    def _attn(self, x, key_mask):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = (q @ k.transpose(-2, -1)) * self.scale
        if key_mask is not None:
            a = a.masked_fill(~key_mask[:, None, None, :].bool(), -1e4)
        a = a.softmax(dim=-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, N, C))

    def _loop_emb(self, t, C, device, dtype):
        d = self.loop_dim
        freqs = 10000.0 ** (-torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
        ang = t * freqs
        emb = torch.cat([ang.sin(), ang.cos()])[:d]
        out = torch.zeros(C, device=device, dtype=dtype); out[:d] = emb.to(dtype)
        return out.view(1, 1, -1)

    def forward(self, x, key_mask):
        e0 = x; h = x
        for t in range(self.K):
            h_in = h + self._loop_emb(t, h.shape[-1], h.device, h.dtype)
            h = h + self.gamma * self._attn(self.norm1(h_in), key_mask)
            h = h + self.gamma * self.ffn(self.norm2(h))
            h = h + self.lti * e0
        return h


class DualViewLoopedEchoNet(nn.Module):
    def __init__(self, n_loops=4, n_heads=8, loop_dim=64, n_frames=32):
        super().__init__()
        base = torchvision.models.video.r2plus1d_18(weights=None)
        base.fc = nn.Linear(base.fc.in_features, 1)
        self.stem = base.stem
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        T4 = max(n_frames // 8, 1)
        self.npv = T4 * 7 * 7
        self.pos_emb = nn.Parameter(torch.zeros(1, 2 * self.npv, 512))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.view_emb = nn.Parameter(torch.zeros(2, 512))
        nn.init.trunc_normal_(self.view_emb, std=0.02)
        self.refiner = DualRefiner(512, n_heads=n_heads, K=n_loops, loop_dim=loop_dim)
        self.head = nn.Linear(512, 1); self.head.bias.data.fill_(60.0)

    def _backbone(self, x):
        x = self.stem(x); x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        return x.flatten(2).transpose(1, 2)

    def forward(self, xa4, xa2, view_mask):
        B = xa4.shape[0]
        ta4 = self._backbone(xa4) + self.view_emb[0]
        ta2 = self._backbone(xa2) + self.view_emb[1]
        tok = torch.cat([ta4, ta2], dim=1) + self.pos_emb
        km = torch.cat([view_mask[:, 0:1].expand(B, self.npv),
                        view_mask[:, 1:2].expand(B, self.npv)], dim=1)
        tok = self.refiner(tok, km)
        denom = km.sum(dim=1, keepdim=True).clamp_min(1.0)
        feat = (tok * km.unsqueeze(-1)).sum(dim=1) / denom
        return self.head(feat).squeeze(-1)


class SegDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose3d(512, 256, (1, 2, 2), stride=(1, 2, 2)),
            nn.BatchNorm3d(256), nn.GELU(),
            nn.ConvTranspose3d(256, 128, (1, 2, 2), stride=(1, 2, 2)),
            nn.BatchNorm3d(128), nn.GELU(),
            nn.ConvTranspose3d(128, 64, (1, 2, 2), stride=(1, 2, 2)),
            nn.BatchNorm3d(64), nn.GELU(),
            nn.ConvTranspose3d(64, 1, (1, 2, 2), stride=(1, 2, 2)),
        )

    def forward(self, layer4_feat):
        return self.up(layer4_feat)


class DualViewMultiTask(DualViewLoopedEchoNet):
    # The cavity decoder is only used in training; it is kept so the checkpoints load with strict=True.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seg_decoder = SegDecoder()
