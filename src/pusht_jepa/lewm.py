"""LeWM (LeWorldModel), copied from github.com/lucas-maes/le-wm (MIT License, Copyright (c) 2026 Lucas Maes).

Module classes, the loss, SIGReg and rollout follow le-wm's module.py, jepa.py and train.py
(stable-worldmodel 0.1.1) line for line, with the same submodule names, so the official
checkpoint loads with strict=True. Only additions: build_lewm()/harness_config() (sizes as arguments) and
rollout_with_context(), the interface our metrics use.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from transformers import ViTConfig, ViTModel


def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        # persistent=False: le-wm keeps SIGReg outside the model, so its buffers are not in the checkpoint
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", window, persistent=False)
        self.register_buffer("weights", weights * window, persistent=False)

    def forward(self, proj):
        """proj: (T, B, D)"""
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()
        )

    def forward(self, x, causal=True):
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Transformer(nn.Module):
    """Transformer of AdaLN-zero blocks (le-wm's Transformer with block_class=ConditionalBlock)."""

    def __init__(self, input_dim, hidden_dim, output_dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])
        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.cond_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.output_proj = nn.Linear(hidden_dim, output_dim) if hidden_dim != output_dim else nn.Identity()
        for _ in range(depth):
            self.layers.append(ConditionalBlock(hidden_dim, heads, dim_head, mlp_dim, dropout))

    def forward(self, x, c=None):
        x = self.input_proj(x)
        if c is not None:
            c = self.cond_proj(c)
        for block in self.layers:
            x = block(x, c)
        x = self.norm(x)
        x = self.output_proj(x)
        return x


class Embedder(nn.Module):
    def __init__(self, input_dim=10, smoothed_dim=10, emb_dim=10, mlp_scale=4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """x: (B, T, D)"""
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        return self.embed(x)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=None, norm_fn=nn.LayerNorm, act_fn=nn.GELU):
        super().__init__()
        norm = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    """Autoregressive predictor for next-step embedding prediction."""

    def __init__(self, *, num_frames, depth, heads, mlp_dim, input_dim, hidden_dim, output_dim=None,
                 dim_head=64, dropout=0.0, emb_dropout=0.0):
        super().__init__()
        self.num_frames = num_frames
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(input_dim, hidden_dim, output_dim or input_dim, depth, heads,
                                       dim_head, mlp_dim, dropout)

    def forward(self, x, c):
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        return self.transformer(x, c)


class LeWM(nn.Module):
    def __init__(self, encoder, predictor, action_encoder, projector, pred_proj):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector
        self.pred_proj = pred_proj

    def encode_sequence(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) ImageNet-normalised pixels -> (B, T, D) embeddings (le-wm JEPA.encode)."""
        b = pixels.size(0)
        out = self.encoder(rearrange(pixels, "b t ... -> (b t) ..."), interpolate_pos_encoding=True)
        emb = self.projector(out.last_hidden_state[:, 0])  # CLS token
        return rearrange(emb, "(b t) d -> b t d", b=b)

    def predict(self, emb, act_emb):
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))

    def rollout_with_context(self, z_ctx, actions_ctx, actions_plan):
        """Autoregressive rollout as in le-wm LeWM.rollout: each step sees the last num_frames embeddings.

        z_ctx (B, C, D); actions_ctx (B, C-1, A) taken at context frames 0..C-2; actions_plan (B, K, A),
        the first taken at the last context frame. Returns the K predicted embeddings (B, K, D).
        """
        act_emb = self.action_encoder(torch.cat([actions_ctx, actions_plan], dim=1))
        hs, c = self.predictor.num_frames, z_ctx.size(1)
        embs = list(z_ctx.unbind(1))
        for t in range(actions_plan.size(1)):
            lo = max(0, c + t - hs)
            embs.append(self.predict(torch.stack(embs[lo:], 1), act_emb[:, lo : c + t])[:, -1])
        return torch.stack(embs[c:], 1)


def build_lewm(action_dim: int = 10, img_size: int = 224, history_size: int = 3, patch_size: int = 14,
               enc_depth: int = 12, pred_depth: int = 6, pred_heads: int = 16, pred_dim_head: int = 64,
               pred_mlp: int = 2048, proj_hidden: int = 2048, norm: str = "batch", dropout: float = 0.1) -> LeWM:
    """le-wm config/train/model/lewm.yaml with embed_dim 192 (vit_hf 'tiny'). Defaults = the official model."""
    vit = ViTModel(
        ViTConfig(hidden_size=192, num_hidden_layers=enc_depth, num_attention_heads=3, intermediate_size=768,
                  image_size=img_size, patch_size=patch_size),
        add_pooling_layer=False,
        use_mask_token=False,
    )
    vit.config.interpolate_pos_encoding = True
    norm_fn = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm}[norm]
    return LeWM(
        encoder=vit,
        predictor=Predictor(num_frames=history_size, input_dim=192, hidden_dim=192, output_dim=192, depth=pred_depth,
                            heads=pred_heads, mlp_dim=pred_mlp, dim_head=pred_dim_head, dropout=dropout,
                            emb_dropout=0.0),
        action_encoder=Embedder(input_dim=action_dim, emb_dim=192),
        projector=MLP(192, proj_hidden, 192, norm_fn=norm_fn),
        pred_proj=MLP(192, proj_hidden, 192, norm_fn=norm_fn),
    )


def harness_config(action_dim: int = 10, img_size: int = 224, history_size: int = 3, patch_size: int = 14,
                   enc_depth: int = 12, pred_depth: int = 6, pred_heads: int = 16, pred_dim_head: int = 64,
                   pred_mlp: int = 2048, proj_hidden: int = 2048, norm: str = "batch", dropout: float = 0.1) -> dict:
    """The same model as build_lewm(...) as a stable-worldmodel config.json, so le-wm's eval can load it."""
    norm_fn = {"_target_": {"batch": "torch.nn.BatchNorm1d", "layer": "torch.nn.LayerNorm"}[norm], "_partial_": True}
    mlp = {"_target_": "stable_worldmodel.wm.lewm.module.MLP", "input_dim": 192, "output_dim": 192,
           "hidden_dim": proj_hidden, "norm_fn": norm_fn}
    return {
        "_target_": "stable_worldmodel.wm.lewm.LeWM",
        "encoder": {"_target_": "stable_pretraining.backbone.utils.vit_hf", "size": "tiny", "patch_size": patch_size,
                    "image_size": img_size, "pretrained": False, "use_mask_token": False,
                    "num_hidden_layers": enc_depth},
        "predictor": {"_target_": "stable_worldmodel.wm.lewm.module.Predictor", "num_frames": history_size,
                      "input_dim": 192, "hidden_dim": 192, "output_dim": 192, "depth": pred_depth, "heads": pred_heads,
                      "mlp_dim": pred_mlp, "dim_head": pred_dim_head, "dropout": dropout, "emb_dropout": 0.0},
        "action_encoder": {"_target_": "stable_worldmodel.wm.lewm.module.Embedder", "input_dim": action_dim,
                           "emb_dim": 192},
        "projector": mlp,
        "pred_proj": dict(mlp),
    }


def lewm_loss(model: LeWM, sigreg: SIGReg, pixels, actions, history_size: int = 3, num_preds: int = 1,
              sigreg_weight: float = 0.09):
    """le-wm train.py lejepa_forward. pixels (B, history+num_preds, 3, H, W); actions (B, >=history, A)."""
    actions = torch.nan_to_num(actions, 0.0)
    emb = model.encode_sequence(pixels)
    act_emb = model.action_encoder(actions)
    pred_emb = model.predict(emb[:, :history_size], act_emb[:, :history_size])
    pred_loss = (pred_emb - emb[:, num_preds:]).pow(2).mean()
    sigreg_loss = sigreg(emb.transpose(0, 1))
    return pred_loss + sigreg_weight * sigreg_loss, pred_loss, sigreg_loss, emb
