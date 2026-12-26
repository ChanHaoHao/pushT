"""LeWorldModel-style end-to-end JEPA architecture and SIGReg regularizer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer (Epps-Pulley statistic).

    Pushes the batch embedding distribution toward N(0, I) by matching 1D random
    projections in characteristic-function space. Runs in float32 for numerical stability.
    """

    def __init__(self, num_proj: int = 256, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_proj = num_proj
        self.knots = knots
        self.t_max = t_max

        t = torch.linspace(0.0, t_max, knots, dtype=torch.float32)
        dt = t_max / max(1, knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        window = torch.exp(-0.5 * t * t)

        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi_0", window, persistent=False)
        self.register_buffer("weights", weights * window, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Flatten arbitrary leading dimensions (e.g. (B, T, D) -> (N, D))
        z_flat = z.reshape(-1, z.shape[-1]).float()
        n, d = z_flat.shape
        if n < 2:
            return z_flat.new_tensor(0.0)

        # Random unit directions on S^(D-1)
        dirs = torch.randn(d, self.num_proj, device=z_flat.device, dtype=torch.float32)
        dirs = F.normalize(dirs, p=2, dim=0)

        # Project embeddings onto 1D slices: (N, M)
        proj = z_flat @ dirs

        # Empirical characteristic function on knots t: angles (N, M, K)
        angles = proj.unsqueeze(-1) * self.t.view(1, 1, -1)
        cos_mean = torch.cos(angles).mean(dim=0)  # (M, K)
        sin_mean = torch.sin(angles).mean(dim=0)  # (M, K)

        diff_real = cos_mean - self.phi_0.view(1, -1)
        err_sq = diff_real.pow(2) + sin_mean.pow(2)  # (M, K)

        # Exact Epps-Pulley statistic scaled by N: O(1) for N(0, I), huge for collapse
        stat = (err_sq * self.weights.view(1, -1)).sum(dim=-1) * n
        return stat.mean()


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """Compact Vision Transformer encoder mapping RGB images -> latent vector z."""

    def __init__(
        self,
        img_size: int = 96,
        patch_size: int = 8,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        latent_dim: int = 192,
        dropout: float = 0.0,
        proj_hidden: int | None = None,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.grad_checkpoint = grad_checkpoint
        num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim * 2, proj_hidden or embed_dim * 2),
            nn.GELU(),
            nn.Linear(proj_hidden or embed_dim * 2, latent_dim, bias=False),
            nn.BatchNorm1d(latent_dim, affine=False, eps=1e-4, momentum=0.05),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.blocks.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Keep Xavier init on projector so embeddings start well-conditioned
        for m in self.projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_h: bool = False):
        # x: (B, 3, H, W); return_h also returns the pre-projector readout h (for SADL)
        b = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, D)
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        # Recompute block activations in backward to fit the 12-layer encoder in 6 GB
        ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            tokens = checkpoint(blk, tokens, use_reentrant=False) if ckpt else blk(tokens)
        tokens = self.norm(tokens)
        # Combine CLS token + patch mean for stronger spatial coverage in PushT
        feat = torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=-1)
        # Run projector + BatchNorm in float32 to avoid BF16 quantization of subtle frame diffs
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            z = self.projector(feat.float())
        return (z, feat) if return_h else z


class CNNEncoder(nn.Module):
    """Lightweight strided ConvNet encoder preserving 6x6 spatial layout for PushT."""

    def __init__(self, img_size: int = 96, latent_dim: int = 192, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),    # 96 -> 48
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),   # 48 -> 24
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 24 -> 12
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1), # 12 -> 6
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, 32, kernel_size=1),                       # 6x6x32 = 1152
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            flat_dim = self.conv(dummy).numel()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat_dim, 384),
            nn.GELU(),
            nn.Linear(384, latent_dim, bias=False),
            nn.BatchNorm1d(latent_dim, affine=False, eps=1e-4, momentum=0.05),
        )

    def forward(self, x: torch.Tensor, return_h: bool = False):
        feat = self.conv(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            z = self.head(feat.float())
        return (z, feat.flatten(1)) if return_h else z


class WideCausalAttention(nn.Module):
    """Causal self-attention whose inner width heads*dim_head may differ from dim (as in LeWM's predictor)."""

    def __init__(self, dim: int, num_heads: int, dim_head: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.to_qkv = nn.Linear(dim, 3 * num_heads * dim_head, bias=False)
        self.out = nn.Linear(num_heads * dim_head, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q, k, v = self.to_qkv(x).view(b, t, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, -1))


class AdaLNBlock(nn.Module):
    """Causal Transformer block conditioned on action embeddings via AdaLN-Zero."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        mlp_dim: int | None = None,
        dim_head: int | None = None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        # dim_head=None keeps nn.MultiheadAttention so checkpoints saved before this option still load
        self.attn = (
            WideCausalAttention(dim, num_heads, dim_head, dropout)
            if dim_head
            else nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = mlp_dim or int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        # Predict (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        # Zero-init AdaLN modulation so blocks start near identity
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_mlp(cond).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale1) + shift1
        if isinstance(self.attn, WideCausalAttention):
            attn_out = self.attn(h1)
        else:
            attn_out, _ = self.attn(h1, h1, h1, attn_mask=causal_mask, is_causal=True, need_weights=False)
        x = x + gate1 * attn_out
        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.mlp(h2)
        return x


class CausalActionPredictor(nn.Module):
    """Predicts next latent embeddings z_{t+1} given past latents z_{<=t} and actions a_{<=t}."""

    def __init__(
        self,
        latent_dim: int = 192,
        action_dim: int = 2,
        dim: int = 192,
        depth: int = 4,
        num_heads: int = 6,
        max_len: int = 32,
        dropout: float = 0.0,
        residual: bool = False,
        mlp_dim: int | None = None,
        dim_head: int | None = None,
    ):
        super().__init__()
        self.max_len = max_len
        self.residual = residual
        self.latent_in = nn.Linear(latent_dim, dim)
        self.action_embed = nn.Sequential(
            nn.Linear(action_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [AdaLNBlock(dim, num_heads, mlp_ratio=4.0, dropout=dropout, mlp_dim=mlp_dim, dim_head=dim_head) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, latent_dim)

    def forward(self, z_hist: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_hist:  (B, T, latent_dim) latents z_0 .. z_{T-1}
            actions: (B, T, action_dim) actions a_0 .. a_{T-1}
        Returns:
            z_pred:  (B, T, latent_dim) predictions z_hat_1 .. z_hat_T
        """
        b, t, _ = z_hist.shape
        if t > self.max_len:
            z_hist = z_hist[:, -self.max_len :]
            actions = actions[:, -self.max_len :]
            t = self.max_len

        cond = self.action_embed(actions)
        x = self.latent_in(z_hist) + self.pos_embed[:, :t]

        # Upper-triangular boolean mask (True = masked out)
        causal_mask = torch.triu(
            torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1
        )
        for blk in self.blocks:
            x = blk(x, cond, causal_mask)

        out = self.head(self.final_norm(x))
        if self.residual:
            return z_hist + out
        return out


class PushTJEPA(nn.Module):
    """End-to-end pixel JEPA world model with SIGReg anti-collapse loss."""

    def __init__(self, cfg: dict):
        super().__init__()
        mcfg = cfg["model"]
        enc_type = mcfg.get("encoder_type", "vit_tiny")
        img_size = int(mcfg.get("img_size", 96))
        latent_dim = int(mcfg.get("latent_dim", 192))
        dropout = float(mcfg.get("dropout", 0.0))

        if enc_type == "vit_tiny":
            self.encoder = ViTEncoder(
                img_size=img_size,
                patch_size=int(mcfg.get("patch_size", 8)),
                embed_dim=int(mcfg.get("enc_dim", 192)),
                depth=int(mcfg.get("enc_depth", 6)),
                num_heads=int(mcfg.get("enc_heads", 3)),
                latent_dim=latent_dim,
                dropout=dropout,
                proj_hidden=mcfg.get("proj_hidden"),
                grad_checkpoint=bool(mcfg.get("grad_checkpoint", False)),
            )
        elif enc_type == "cnn":
            self.encoder = CNNEncoder(
                img_size=img_size,
                latent_dim=latent_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown encoder_type: {enc_type}")

        max_len = max(32, int(cfg.get("data", {}).get("seq_len", 8)) + int(cfg.get("planner", {}).get("horizon", 10)) + 4)
        self.predictor = CausalActionPredictor(
            latent_dim=latent_dim,
            action_dim=int(mcfg.get("action_dim", 2)),
            dim=int(mcfg.get("pred_dim", 192)),
            depth=int(mcfg.get("pred_depth", 4)),
            num_heads=int(mcfg.get("pred_heads", 6)),
            max_len=max_len,
            dropout=dropout,
            residual=bool(mcfg.get("pred_residual", False)),
            mlp_dim=mcfg.get("pred_mlp_dim"),
            dim_head=mcfg.get("pred_dim_head"),
        )
        self.sigreg = SIGReg(
            num_proj=int(mcfg.get("sigreg_num_proj", 256)),
            knots=int(mcfg.get("sigreg_knots", 17)),
            t_max=float(mcfg.get("sigreg_t_max", 3.0)),
        )
        self.latent_dim = latent_dim

    def encode_sequence(self, obs: torch.Tensor, return_h: bool = False):
        """Encode (B, T, 3, H, W) -> (B, T, D)."""
        b, t, c, h, w = obs.shape
        if return_h:
            z, feat = self.encoder(obs.reshape(b * t, c, h, w), return_h=True)
            return z.reshape(b, t, -1), feat.reshape(b, t, -1)
        z = self.encoder(obs.reshape(b * t, c, h, w))
        return z.reshape(b, t, -1)

    def rollout_latents(self, z_ctx: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Autoregressively imagine future latents given context latents and action plan.

        Args:
            z_ctx:   (B, C, D) context latent sequence ending at current step t
            actions: (B, H, A) planned actions [a_t, ..., a_{t+H-1}]
        Returns:
            z_future: (B, H, D) imagined latents [z_{t+1}, ..., z_{t+H}]
        """
        h = actions.shape[1]
        z_seq = z_ctx
        preds = []
        max_len = self.predictor.max_len
        for i in range(h):
            # Take history up to max_len; actions aligned with z_seq
            if z_seq.shape[1] > max_len:
                z_in = z_seq[:, -max_len:]
            else:
                z_in = z_seq
            # Actions used here are past context actions? No: in planning we typically have
            # actions for the imagined horizon; callers provide full aligned actions if available,
            # or we can roll from single-step z_t when actions_ctx is absent.
            raise_msg = "Use rollout_with_context(z_ctx, actions_ctx, actions_plan)."
            raise RuntimeError(raise_msg)
        return torch.stack(preds, dim=1)

    def rollout_with_context(
        self,
        z_ctx: torch.Tensor,
        actions_ctx: torch.Tensor,
        actions_plan: torch.Tensor,
    ) -> torch.Tensor:
        """Autoregressive latent rollout given history context and future action plan.

        Args:
            z_ctx:        (B, C, D) embeddings [z_{t-C+1}, ..., z_t]
            actions_ctx:  (B, C-1, A) past actions [a_{t-C+1}, ..., a_{t-1}] (may have length 0)
            actions_plan: (B, H, A) candidate future actions [a_t, ..., a_{t+H-1}]
        Returns:
            z_future: (B, H, D) predicted embeddings [z_{t+1}, ..., z_{t+H}]
        """
        b, h, _ = actions_plan.shape
        z_seq = z_ctx
        a_hist = actions_ctx
        max_len = self.predictor.max_len
        preds = []

        for step in range(h):
            a_step = actions_plan[:, step : step + 1]
            a_seq = torch.cat([a_hist, a_step], dim=1) if a_hist.shape[1] > 0 else a_step
            z_in = z_seq[:, -max_len:]
            a_in = a_seq[:, -max_len:]
            z_next = self.predictor(z_in, a_in)[:, -1:, :]
            preds.append(z_next)
            z_seq = torch.cat([z_seq, z_next], dim=1)
            a_hist = a_seq

        return torch.cat(preds, dim=1)


def _logdet_capacity(cov: torch.Tensor, snr: float) -> torch.Tensor:
    """Normalized finite-SNR log-det capacity in [0, 1]: logdet(I + snr*C) / (d*log(1+snr))."""
    eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    return (torch.linalg.slogdet(eye + snr * cov)[1] / (cov.shape[0] * math.log1p(snr))).clamp(0.0, 1.0)


def _excitation_capacity(x: torch.Tensor, snr: float, eps: float) -> torch.Tensor:
    """Capacity of Cov(x) / E[x^2]: drops when a shared mean eats the energy, not only on rank loss."""
    c = x - x.mean(0, keepdim=True)
    return _logdet_capacity(c.T @ c / x.shape[0] / x.square().mean().clamp_min(eps), snr)


def sadl_bridge(
    h: torch.Tensor,
    z: torch.Tensor,
    sigreg_loss: torch.Tensor,
    sigreg: SIGReg,
    ridge: float = 1e-3,
    snr: float = 9.0,
    demand_alpha: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """SADL supply regularizer (Sun et al., arXiv 2611.21596; port of zju3dv/SADL
    CanonicalCapacityMatching, mode reference_excitation_free_energy).

    BatchNorm in the projector hides an encoder readout h that is dominated by an
    input-shared component. Penalize [log demand(z) - log supply(h)]_+^2 where demand
    comes only from detached z and supply = min(excitation(h), CCA capacity h -> sg(z)),
    so gradients reach the encoder only.
    """
    with torch.amp.autocast(device_type=h.device.type, enabled=False):
        h = h.reshape(-1, h.shape[-1]).float()
        z_sg = z.detach().reshape(-1, z.shape[-1]).float()
        n = h.shape[0]
        hc = h - h.mean(0, keepdim=True)
        zc = z_sg - z_sg.mean(0, keepdim=True)
        cov_h, cov_z, cov_hz = hc.T @ hc / n, zc.T @ zc / n, hc.T @ zc / n
        # Regularized CCA (relative ridge kept in autograd, as upstream does).
        chol_h = torch.linalg.cholesky(cov_h + ridge * cov_h.diagonal().mean().clamp_min(eps) * torch.eye(cov_h.shape[0], device=h.device))
        chol_z = torch.linalg.cholesky(cov_z + ridge * cov_z.diagonal().mean().clamp_min(eps) * torch.eye(cov_z.shape[0], device=h.device))
        canon = torch.linalg.solve_triangular(
            chol_z, torch.linalg.solve_triangular(chol_h, cov_hz, upper=False).T, upper=False
        ).T
        gram = canon @ canon.T if canon.shape[0] <= canon.shape[1] else canon.T @ canon
        supply = torch.minimum(_excitation_capacity(h, snr, eps), _logdet_capacity(gram, snr))

        with torch.no_grad():
            # D(0): SIGReg energy at complete collapse, so D(z)/D(0) is dimensionless.
            d0 = sigreg(torch.zeros_like(z_sg)).clamp_min(eps)
            external = (1.0 - sigreg_loss.detach().float() / d0).clamp(0.0, 1.0)
            attainable = _excitation_capacity(z_sg, snr, eps)
            demand = external.pow(1.0 - demand_alpha) * attainable.pow(demand_alpha)
        gap = F.relu(torch.log(demand + eps) - torch.log(supply + eps))
        return gap.square()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
