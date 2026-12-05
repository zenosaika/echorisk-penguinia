"""Task 1 models. All use an R(2+1)D-18 backbone initialised from EchoNet-Dynamic,
shared between the A4C and A2C views."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from paths import ECHONET_WEIGHTS


def r2plus1d_echonet(pretrained_path=ECHONET_WEIGHTS):
    base = torchvision.models.video.r2plus1d_18()
    base.fc = nn.Linear(base.fc.in_features, 1)
    if pretrained_path:
        ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        missing, unexpected = base.load_state_dict(state, strict=False)
        print(f"  EchoNet-Dynamic init: missing={len(missing)} unexpected={len(unexpected)}")
    return base


class SegGatedDual(nn.Module):
    """Cons arm. A 1x1x1 conv head on layer 4 predicts a soft LV-cavity map that
    weights the spatio-temporal pooling. View features are averaged over the views
    that are present."""

    def __init__(self, pretrained_path=ECHONET_WEIGHTS):
        super().__init__()
        base = r2plus1d_echonet(pretrained_path)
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

    def _pool(self, feat):
        seg_logits = self.seg_head(feat)
        attn = torch.sigmoid(seg_logits)
        denom = attn.sum(dim=(2, 3, 4)).clamp_min(1e-3)
        return (feat * attn).sum(dim=(2, 3, 4)) / denom, seg_logits

    def forward(self, xa4, xa2, view_mask, return_seg=False):
        pool_a4, seg_a4 = self._pool(self._backbone(xa4))
        pool_a2, seg_a2 = self._pool(self._backbone(xa2))
        w = view_mask
        denom = w.sum(dim=1, keepdim=True).clamp_min(1.0)
        feat = (pool_a4 * w[:, 0:1] + pool_a2 * w[:, 1:2]) / denom
        pred = self.head(feat).squeeze(-1)
        return (pred, seg_a4, seg_a2) if return_seg else pred


class DualRefiner(nn.Module):
    """Weight-tied attention block over the concatenated A4C + A2C layer-4 tokens,
    applied K times. gamma and lti start at zero, so at initialisation the block is
    the identity and the model equals EchoNet-Dynamic with a new head."""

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


class SegDecoder(nn.Module):
    """(B, 512, 4, 7, 7) layer-4 features to (B, 1, 4, 112, 112) cavity logits."""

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

    def forward(self, x):
        return self.up(x)


class DualViewMultiTask(nn.Module):
    """Cavity, Hybrid and A2C-Only arms: LVEF from the refined, mask-pooled tokens
    of both views, plus a cavity decoder on each view's layer-4 features that is
    only used for the training loss."""

    def __init__(self, n_loops=1, n_heads=8, loop_dim=64, n_frames=32,
                 pretrained_path=ECHONET_WEIGHTS):
        super().__init__()
        base = r2plus1d_echonet(pretrained_path)
        self.stem = base.stem
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        T4 = max(n_frames // 8, 1)
        self.npv = T4 * 7 * 7  # tokens per view
        self.pos_emb = nn.Parameter(torch.zeros(1, 2 * self.npv, 512))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.view_emb = nn.Parameter(torch.zeros(2, 512))
        nn.init.trunc_normal_(self.view_emb, std=0.02)
        self.refiner = DualRefiner(512, n_heads=n_heads, K=n_loops, loop_dim=loop_dim)
        self.head = nn.Linear(512, 1); self.head.bias.data.fill_(60.0)
        self.seg_decoder = SegDecoder()

    def _backbone(self, x):
        x = self.stem(x); x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)

    def forward(self, xa4, xa2, view_mask, want_seg=False):
        B = xa4.shape[0]
        f_a4 = self._backbone(xa4)
        f_a2 = self._backbone(xa2)
        ta4 = f_a4.flatten(2).transpose(1, 2) + self.view_emb[0]
        ta2 = f_a2.flatten(2).transpose(1, 2) + self.view_emb[1]
        tok = torch.cat([ta4, ta2], dim=1) + self.pos_emb
        km = torch.cat([view_mask[:, 0:1].expand(B, self.npv),
                        view_mask[:, 1:2].expand(B, self.npv)], dim=1)
        tok = self.refiner(tok, km)
        denom = km.sum(dim=1, keepdim=True).clamp_min(1.0)
        feat = (tok * km.unsqueeze(-1)).sum(dim=1) / denom
        pred = self.head(feat).squeeze(-1)
        if want_seg:
            return pred, self.seg_decoder(f_a4).squeeze(1), self.seg_decoder(f_a2).squeeze(1)
        return pred
