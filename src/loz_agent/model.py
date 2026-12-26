"""Control-Layer RL neural network (`ControlNet`) ported to Zelda 1 (`zobs_v1`).

Mirrors ``TrainingOfTheAgent/src/bota_agent/model.py`` while adapting all input branches
to the Vision-parity ``zobs_v1`` observation contract:
  1. Inputs: strictly room-local ``zobs_v1`` (``hud_map`` is excluded — reserved for Hippocampus).
  2. Modality encoders:
     - ``SelfEncoder``: ``link_hud (39)`` + ``exits (5x6=30)`` + ``intent_vec (17)`` -> ``player_ctx (128)``.
     - ``GridEncoder``: ``22x32`` fair tile grid (8 classes) + ``goal_grid (1)`` + isotropic
       player-relative CoordConv (3) -> 3x Conv2d(3x3) -> bilinear sample at Link (``local_grid``, 64)
       + spatial max/mean pool (``global_grid``, 64).
     - ``EntityEncoder``: shared sprite embedding (256 -> 16, OOV = 0) + Vision-parity ego geometry
       & enemy-facing flank features (``flank_cos``, ``flank_sin``) -> 4 category MLPs ->
       4x (Masked Multi-Head Cross-Attention + Masked Max-Pool) = 512.
  3. Fusion trunk + Core:
     - Concat(768) -> LN -> Linear(768 -> 256) -> SiLU -> LN (``fused``).
     - Default core: ``GRU-256`` (``b_hz = +1.0``, block-wise orthogonal ``weight_hh``, ``LayerNorm``)
       with reactive skip connection ``concat(fused, LN(h_t))`` (512-d).
     - Ablation flag ``core="mlp"`` for stateless feedforward comparison.
  4. Actor-Critic heads:
     - Factored ``MultiDiscrete([5, 6])`` (``move_face``, ``use_weapon``) with fair action masks
       ``allow_move`` & ``allow_weapon`` from ``zobs_v1``.
     - Fair Critic ``V(s)`` reading strictly ``zobs_v1``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from loz_harness.constants import (
    ACTION_NVEC,
    ENEMY_FEATURES,
    EXIT_FEATURES,
    EXIT_SLOTS,
    GRID_COLS,
    GRID_ROWS,
    HOSTILE_FEATURES,
    INTENT_DIM,
    LINK_HUD_DIM,
    NUM_TILE_CLASSES,
    PICKUP_FEATURES,
    WEAPON_FEATURES,
)

ISO_TILE_SCALE = float(GRID_COLS)  # 32.0 (isotropic scale for 22x32 CoordConv)

ZOBS_MODEL_KEYS = (
    "link_hud",
    "exits",
    "grid",
    "intent_vec",
    "goal_grid",
    "enemies",
    "enemy_mask",
    "hostile",
    "hostile_mask",
    "weapons",
    "weapon_mask",
    "pickups",
    "pickup_mask",
    "allow_move",
    "allow_weapon",
)


def configure_device(device: str | torch.device | None = None, vram_headroom_gb: float = 4.0) -> torch.device:
    """Select torch device and enforce VRAM headroom on CUDA (default: keep ~4 GB free of 24 GB)."""
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        if vram_headroom_gb > 0 and total_gb > vram_headroom_gb:
            frac = max(0.1, min(0.95, (total_gb - vram_headroom_gb) / total_gb))
            torch.cuda.set_per_process_memory_fraction(frac, device=idx)
    return dev


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for Zelda 1 ``ControlNet`` (``zobs_v1``)."""

    core: str = "gru"                 # "gru" (default, with reactive skip) or "mlp"
    use_self_attn: bool = False       # optional 1-layer entity self-attention
    fair_action_mask: bool = True     # apply allow_move & allow_weapon masks
    reset_hidden_on_room: bool = True

    d_self: int = 128
    d_grid: int = 64
    d_ent: int = 64
    ent_heads: int = 4
    d_sprite_emb: int = 16
    d_trunk: int = 256
    gru_update_bias: float = 1.0

    num_sprites: int = 255            # covers NES IDs 0x01..0x68, weapons 0x70..0x76, pickups 0x80..0xBF
    num_tile_classes: int = NUM_TILE_CLASSES

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ortho_linear(in_features: int, out_features: int, gain: float = math.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias)
    return layer


def _init_gru(gru: nn.GRU, update_bias: float = 1.0) -> None:
    """Block-wise orthogonal ``weight_hh`` and positive update-gate bias ``b_hz`` (PyTorch [H:2H])."""
    h = gru.hidden_size
    for name, param in gru.named_parameters():
        if name.startswith("weight_ih"):
            nn.init.orthogonal_(param, gain=1.0)
        elif name.startswith("weight_hh"):
            for k in range(3):
                nn.init.orthogonal_(param.data[k * h : (k + 1) * h], gain=1.0)
        elif name.startswith("bias_ih"):
            nn.init.zeros_(param)
        elif name.startswith("bias_hh"):
            nn.init.zeros_(param)
            param.data[h : 2 * h].fill_(float(update_bias))


class CrossAttnMaxPool(nn.Module):
    """Per-pool Masked Multi-Head Cross-Attention (d) + Masked Max-Pool (d) -> (2d).

    Empty masks output exact zeros (zero NaN safety).
    """

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.q_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.k_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.v_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.out_proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        has_any_f = mask.any(dim=1, keepdim=True).to(tokens.dtype)

        q = self.q_proj(query).view(b, self.num_heads, 1, self.d_head)
        k = self.k_proj(tokens).view(b, n, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(tokens).view(b, n, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
        weights = F.softmax(scores, dim=-1) * mask[:, None, None, :].to(tokens.dtype)

        attn = torch.matmul(weights, v).transpose(1, 2).reshape(b, d)
        attn = self.ln(self.out_proj(attn)) * has_any_f

        neg_inf = torch.finfo(tokens.dtype).min if tokens.dtype.is_floating_point else -1e9
        max_pool = tokens.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values * has_any_f
        return torch.cat([attn, max_pool], dim=-1)


class EntitySelfAttentionBlock(nn.Module):
    """Optional pre-LN 1-layer masked self-attention across all entity tokens."""

    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = _ortho_linear(d_model, 3 * d_model, gain=1.0)
        self.proj = _ortho_linear(d_model, d_model, gain=1.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            _ortho_linear(d_model, 2 * d_model),
            nn.SiLU(),
            _ortho_linear(2 * d_model, d_model, gain=1.0),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, n, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
        w = F.softmax(scores, dim=-1) * mask[:, None, None, :].to(scores.dtype)
        out = torch.matmul(w, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(out) * mask.unsqueeze(-1).to(x.dtype)
        x = x + self.ffn(self.ln2(x)) * mask.unsqueeze(-1).to(x.dtype)
        return x


class SelfEncoder(nn.Module):
    """Encodes ``link_hud (39)``, ``exits (5x6)``, and ``intent_vec (17)`` -> ``(B, d_self)``."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.in_dim = LINK_HUD_DIM + EXIT_SLOTS * EXIT_FEATURES + INTENT_DIM  # 39 + 30 + 17 = 86
        self.net = nn.Sequential(
            _ortho_linear(self.in_dim, cfg.d_self),
            nn.LayerNorm(cfg.d_self),
            nn.SiLU(),
            _ortho_linear(cfg.d_self, cfg.d_self),
            nn.LayerNorm(cfg.d_self),
            nn.SiLU(),
        )

    def forward(
        self,
        link_hud: torch.Tensor,
        exits: torch.Tensor,
        intent_vec: torch.Tensor,
    ) -> torch.Tensor:
        b = link_hud.shape[0]
        x = torch.cat([link_hud, exits.reshape(b, -1), intent_vec], dim=-1)
        return self.net(x)


class GridEncoder(nn.Module):
    """3-layer 3x3 CoordConv CNN over the ``22x32`` playfield grid + ``goal_grid`` geodesic field."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        in_ch = cfg.num_tile_classes + 1 + 3  # 8 tile classes + 1 goal_grid + 3 isotropic CoordConv = 12
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, cfg.d_grid, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(cfg.d_grid, cfg.d_grid, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        for m in self.conv:
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)

        self.global_proj = nn.Sequential(
            _ortho_linear(2 * cfg.d_grid, cfg.d_grid),
            nn.SiLU(),
        )

        gy, gx = torch.meshgrid(
            torch.arange(GRID_ROWS, dtype=torch.float32) + 0.5,
            torch.arange(GRID_COLS, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        self.register_buffer("_gx", gx[None, None], persistent=False)
        self.register_buffer("_gy", gy[None, None], persistent=False)

    def forward(
        self,
        grid: torch.Tensor,
        goal_grid: torch.Tensor,
        link_xy_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``link_xy_norm`` is ``[px/256, (py-64)/176]`` from ``link_hud[:, :2]``."""
        b = grid.shape[0]
        dtype = link_xy_norm.dtype

        t_oh = F.one_hot(grid.long().clamp(0, self.cfg.num_tile_classes - 1), self.cfg.num_tile_classes)
        t_oh = t_oh.permute(0, 3, 1, 2).to(dtype)
        gg = goal_grid.unsqueeze(1).to(dtype)

        # Isotropic Link-relative sub-tile coordinates (/32.0 on both axes)
        px_tile = (link_xy_norm[:, 0] * float(GRID_COLS)).view(b, 1, 1, 1)
        py_tile = (link_xy_norm[:, 1] * float(GRID_ROWS)).view(b, 1, 1, 1)
        dx = (self._gx.to(dtype) - px_tile) / ISO_TILE_SCALE
        dy = (self._gy.to(dtype) - py_tile) / ISO_TILE_SCALE
        r = torch.sqrt(dx * dx + dy * dy + 1e-6)

        feat = self.conv(torch.cat([t_oh, gg, dx, dy, r], dim=1))  # (B, d_grid, 22, 32)

        # Bilinear sample at Link's exact continuous playfield position
        gx_norm = (2.0 * link_xy_norm[:, 0] - 1.0).clamp(-1.0, 1.0)
        gy_norm = (2.0 * link_xy_norm[:, 1] - 1.0).clamp(-1.0, 1.0)
        sample_grid = torch.stack([gx_norm, gy_norm], dim=-1).view(b, 1, 1, 2)
        local_grid = F.grid_sample(
            feat, sample_grid, mode="bilinear", padding_mode="border", align_corners=False
        ).view(b, self.cfg.d_grid)

        g_max = feat.amax(dim=(2, 3))
        g_mean = feat.mean(dim=(2, 3))
        global_grid = self.global_proj(torch.cat([g_max, g_mean], dim=-1))
        return local_grid, global_grid


class EntityEncoder(nn.Module):
    """Encodes the 4 masked Vision-parity entity pools into 4x (CrossAttn + MaxPool) = 512."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.sprite_emb = nn.Embedding(cfg.num_sprites + 1, cfg.d_sprite_emb)

        def _ent_mlp(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                _ortho_linear(in_dim, cfg.d_ent),
                nn.LayerNorm(cfg.d_ent),
                nn.SiLU(),
                _ortho_linear(cfg.d_ent, cfg.d_ent),
            )

        self.enemy_mlp = _ent_mlp(cfg.d_sprite_emb + (ENEMY_FEATURES - 1))     # 16 + 20 = 36
        self.hostile_mlp = _ent_mlp(cfg.d_sprite_emb + (HOSTILE_FEATURES - 1)) # 16 + 12 = 28
        self.weapon_mlp = _ent_mlp(cfg.d_sprite_emb + (WEAPON_FEATURES - 1))   # 16 + 12 = 28
        self.pickup_mlp = _ent_mlp(cfg.d_sprite_emb + (PICKUP_FEATURES - 1))   # 16 + 12 = 28

        self.self_attn = EntitySelfAttentionBlock(cfg.d_ent, cfg.ent_heads) if cfg.use_self_attn else None
        self.query_proj = nn.Sequential(
            _ortho_linear(cfg.d_self + cfg.d_grid, cfg.d_ent),
            nn.LayerNorm(cfg.d_ent),
            nn.SiLU(),
        )
        self.pool_enemies = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)
        self.pool_hostile = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)
        self.pool_weapons = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)
        self.pool_pickups = CrossAttnMaxPool(cfg.d_ent, cfg.ent_heads)

    def _embed_sprite(self, raw_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        in_vocab = (raw_ids >= 0) & (raw_ids <= self.cfg.num_sprites)
        safe_ids = raw_ids.clamp(0, self.cfg.num_sprites)
        return self.sprite_emb(safe_ids) * in_vocab.unsqueeze(-1).to(dtype)

    def forward(
        self,
        player_ctx: torch.Tensor,
        local_grid: torch.Tensor,
        enemies: torch.Tensor,
        enemy_mask: torch.Tensor,
        hostile: torch.Tensor,
        hostile_mask: torch.Tensor,
        weapons: torch.Tensor,
        weapon_mask: torch.Tensor,
        pickups: torch.Tensor,
        pickup_mask: torch.Tensor,
    ) -> torch.Tensor:
        dtype = enemies.dtype
        e_tok = self.enemy_mlp(torch.cat([self._embed_sprite(enemies[..., 0].long(), dtype), enemies[..., 1:]], dim=-1))
        h_tok = self.hostile_mlp(torch.cat([self._embed_sprite(hostile[..., 0].long(), dtype), hostile[..., 1:]], dim=-1))
        w_tok = self.weapon_mlp(torch.cat([self._embed_sprite(weapons[..., 0].long(), dtype), weapons[..., 1:]], dim=-1))
        k_tok = self.pickup_mlp(torch.cat([self._embed_sprite(pickups[..., 0].long(), dtype), pickups[..., 1:]], dim=-1))

        e_m, h_m, w_m, k_m = enemy_mask.bool(), hostile_mask.bool(), weapon_mask.bool(), pickup_mask.bool()

        if self.self_attn is not None:
            ne, nh, nw, nk = e_tok.shape[1], h_tok.shape[1], w_tok.shape[1], k_tok.shape[1]
            all_tok = torch.cat([e_tok, h_tok, w_tok, k_tok], dim=1)
            all_mask = torch.cat([e_m, h_m, w_m, k_m], dim=1)
            all_tok = self.self_attn(all_tok, all_mask)
            e_tok, h_tok, w_tok, k_tok = all_tok.split([ne, nh, nw, nk], dim=1)

        q = self.query_proj(torch.cat([player_ctx, local_grid], dim=-1))
        out_e = self.pool_enemies(q, e_tok, e_m)
        out_h = self.pool_hostile(q, h_tok, h_m)
        out_w = self.pool_weapons(q, w_tok, w_m)
        out_k = self.pool_pickups(q, k_tok, k_m)
        return torch.cat([out_e, out_h, out_w, out_k], dim=-1)


class ControlNet(nn.Module):
    """Zelda 1 Control-Layer Actor-Critic (``zobs_v1`` -> ``MultiDiscrete([5, 6])`` + ``V(s)``)."""

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        if self.cfg.core not in ("gru", "mlp"):
            raise ValueError(f"core must be 'gru' or 'mlp', got {self.cfg.core!r}")

        self.self_enc = SelfEncoder(self.cfg)
        self.grid_enc = GridEncoder(self.cfg)
        self.entity_enc = EntityEncoder(self.cfg)

        fuse_in = self.cfg.d_self + 2 * self.cfg.d_grid + 8 * self.cfg.d_ent  # 128 + 128 + 512 = 768
        self.fusion = nn.Sequential(
            nn.LayerNorm(fuse_in),
            _ortho_linear(fuse_in, self.cfg.d_trunk),
            nn.SiLU(),
            nn.LayerNorm(self.cfg.d_trunk),
        )

        if self.cfg.core == "gru":
            self.gru = nn.GRU(self.cfg.d_trunk, self.cfg.d_trunk, batch_first=False)
            _init_gru(self.gru, update_bias=self.cfg.gru_update_bias)
            self.gru_ln = nn.LayerNorm(self.cfg.d_trunk)
            self.mlp_core = None
            head_in = 2 * self.cfg.d_trunk  # reactive skip concat [fused, LN(h_t)] = 512
        else:
            self.gru = None
            self.gru_ln = None
            self.mlp_core = nn.Sequential(
                _ortho_linear(self.cfg.d_trunk, self.cfg.d_trunk),
                nn.LayerNorm(self.cfg.d_trunk),
                nn.SiLU(),
            )
            head_in = self.cfg.d_trunk

        # Factored MultiDiscrete([5, 6]) actor heads + Value head
        self.head_move = _ortho_linear(head_in, int(ACTION_NVEC[0]), gain=0.01)
        self.head_weapon = _ortho_linear(head_in, int(ACTION_NVEC[1]), gain=0.01)
        self.head_value = _ortho_linear(head_in, 1, gain=1.0)

    def initial_hidden(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor | None:
        if self.cfg.core != "gru":
            return None
        dev = device or next(self.parameters()).device
        return torch.zeros((1, batch_size, self.cfg.d_trunk), dtype=torch.float32, device=dev)

    def encode(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Encode ``(B, ...)`` ``zobs_v1`` batch -> ``fused`` ``(B, d_trunk)`` (ignores ``hud_map``)."""
        link_hud = obs["link_hud"]
        player_ctx = self.self_enc(link_hud, obs["exits"], obs["intent_vec"])
        local_grid, global_grid = self.grid_enc(obs["grid"], obs["goal_grid"], link_hud[:, :2])
        ent_feat = self.entity_enc(
            player_ctx=player_ctx,
            local_grid=local_grid,
            enemies=obs["enemies"],
            enemy_mask=obs["enemy_mask"],
            hostile=obs["hostile"],
            hostile_mask=obs["hostile_mask"],
            weapons=obs["weapons"],
            weapon_mask=obs["weapon_mask"],
            pickups=obs["pickups"],
            pickup_mask=obs["pickup_mask"],
        )
        return self.fusion(torch.cat([player_ctx, local_grid, global_grid, ent_feat], dim=-1))

    def _heads(
        self,
        feat: torch.Tensor,
        allow_move: torch.Tensor,
        allow_weapon: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        move_l = self.head_move(feat)
        weapon_l = self.head_weapon(feat)
        if self.cfg.fair_action_mask:
            move_l = move_l.masked_fill(~allow_move.bool(), -1e9)
            weapon_l = weapon_l.masked_fill(~allow_weapon.bool(), -1e9)
        value = self.head_value(feat).squeeze(-1)
        return (move_l, weapon_l), value

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """Single-step forward: ``(B, ...)`` -> ``((move_logits, weapon_logits), value, next_h)``."""
        fused = self.encode(obs)
        if self.cfg.core == "gru":
            assert self.gru is not None and self.gru_ln is not None
            if hidden is None:
                hidden = self.initial_hidden(fused.shape[0], device=fused.device)
            gru_out, next_h = self.gru(fused.unsqueeze(0), hidden)
            feat = torch.cat([fused, self.gru_ln(gru_out.squeeze(0))], dim=-1)
        else:
            assert self.mlp_core is not None
            feat = self.mlp_core(fused)
            next_h = None
        logits, value = self._heads(feat, obs["allow_move"], obs["allow_weapon"])
        return logits, value, next_h

    def forward_seq(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        hidden0: torch.Tensor | None = None,
        resets_seq: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """Sequence-chunk forward for recurrent PPO: ``(T, B, ...)`` -> ``(logits, values, h_last)``."""
        t_steps, batch = obs_seq["link_hud"].shape[:2]
        flat_obs = {k: v.reshape(t_steps * batch, *v.shape[2:]) for k, v in obs_seq.items() if k in ZOBS_MODEL_KEYS}
        fused = self.encode(flat_obs).view(t_steps, batch, self.cfg.d_trunk)

        if self.cfg.core == "gru":
            assert self.gru is not None and self.gru_ln is not None
            h = hidden0 if hidden0 is not None else self.initial_hidden(batch, device=fused.device)
            if resets_seq is None or not bool(resets_seq.any()):
                gru_out, next_h = self.gru(fused, h)
            else:
                outs = []
                reset_ts = torch.nonzero(resets_seq.any(dim=1), as_tuple=False).flatten().tolist()
                prev = 0
                for rt in reset_ts:
                    if rt > prev:
                        span, h = self.gru(fused[prev:rt], h)
                        outs.append(span)
                    keep = (~resets_seq[rt]).to(h.dtype).view(1, batch, 1)
                    h = h * keep
                    prev = rt
                if prev < t_steps:
                    span, h = self.gru(fused[prev:t_steps], h)
                    outs.append(span)
                gru_out = torch.cat(outs, dim=0)
                next_h = h
            feat = torch.cat([fused, self.gru_ln(gru_out)], dim=-1)
        else:
            assert self.mlp_core is not None
            feat = self.mlp_core(fused)
            next_h = None

        logits, values = self._heads(feat, obs_seq["allow_move"], obs_seq["allow_weapon"])
        return logits, values, next_h

    @torch.no_grad()
    def act_step(
        self,
        obs: Mapping[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Vectorized rollout step -> ``(actions [B, 2], log_prob [B], entropy [B], value [B], next_h)``."""
        logits, value, next_h = self.forward_step(obs, hidden)
        dists = [Categorical(logits=l) for l in logits]
        acts = [l.argmax(dim=-1) for l in logits] if deterministic else [d.sample() for d in dists]
        actions = torch.stack(acts, dim=-1)
        log_prob = sum(d.log_prob(a) for d, a in zip(dists, acts))
        entropy = sum(d.entropy() for d in dists)
        return actions, log_prob, entropy, value, next_h

    def evaluate_actions(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        actions_seq: torch.Tensor,
        hidden0: torch.Tensor | None = None,
        resets_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ``(log_prob, entropy, values)`` over ``(T, B, ...)`` sequence chunks."""
        logits, values, _ = self.forward_seq(obs_seq, hidden0=hidden0, resets_seq=resets_seq)
        dists = [Categorical(logits=l) for l in logits]
        log_prob = sum(d.log_prob(actions_seq[..., i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        return log_prob, entropy, values

    def parameter_breakdown(self) -> dict[str, int]:
        cnt = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad) if m is not None else 0
        core_params = cnt(self.gru) + cnt(self.gru_ln) + cnt(self.mlp_core)
        head_params = cnt(self.head_move) + cnt(self.head_weapon) + cnt(self.head_value)
        parts = {
            "self_enc": cnt(self.self_enc),
            "grid_enc": cnt(self.grid_enc),
            "entity_enc": cnt(self.entity_enc),
            "fusion": cnt(self.fusion),
            "core": core_params,
            "heads": head_params,
        }
        parts["total"] = sum(parts.values())
        return parts


def obs_to_torch(
    obs: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    add_batch_dim: bool = False,
) -> dict[str, torch.Tensor]:
    """Convert a NumPy ``zobs_v1`` dict into torch tensors (strictly excluding ``hud_map``)."""
    out: dict[str, torch.Tensor] = {}
    for k in ZOBS_MODEL_KEYS:
        arr = np.ascontiguousarray(obs[k])
        if add_batch_dim:
            arr = arr[None]
        t = torch.from_numpy(arr)
        if k.endswith("_mask") or k.startswith("allow_"):
            t = t.to(device=device, dtype=torch.bool, non_blocking=True)
        elif arr.dtype == np.uint8:
            t = t.to(device=device, dtype=torch.uint8, non_blocking=True)
        else:
            t = t.to(device=device, dtype=torch.float32, non_blocking=True)
        out[k] = t
    return out
