"""Cross-Matching Module (Eq. 12-14 of URoute)."""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossMatchingModule(nn.Module):
    """Aligns query features with N support embeddings via learned attention weights.

    Inputs:
        - ``query_feat``: ``(B, C, H, W)``
        - ``support_feat``: ``(B, N, C, H, W)``
    Output:
        - ``y_cm``: ``(B, C, H, W)``
    """

    def __init__(
        self,
        channels: int = 64,
        avg_mode: str = "channel",
        normalize_support_sum: bool = True,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.avg_mode = str(avg_mode).strip().lower()
        self.normalize_support_sum = bool(normalize_support_sum)

        if self.avg_mode not in ("channel", "spatial"):
            raise ValueError(
                f"Unsupported cross_matching avg_mode={avg_mode!r}. "
                "Expected 'channel' or 'spatial'."
            )

        self.pair_conv = nn.Sequential(
            nn.Conv2d(2 * self.channels, self.channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        if self.avg_mode == "channel":
            # CBAM-style spatial attention map: (B*N, 1, H, W)
            self.attn_conv = nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=True)
        else:
            # Channel attention map: (B*N, C, 1, 1)
            self.attn_conv = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=True)

        self.sigmoid = nn.Sigmoid()
        self.out_proj = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        query_feat: torch.Tensor,
        support_feat: torch.Tensor,
    ) -> torch.Tensor:
        if query_feat.ndim != 4:
            raise ValueError(f"Expected query_feat shape (B, C, H, W), got {tuple(query_feat.shape)}.")
        if support_feat.ndim != 5:
            raise ValueError(
                f"Expected support_feat shape (B, N, C, H, W), got {tuple(support_feat.shape)}."
            )

        b, c, h, w = query_feat.shape
        b_s, n_shots, c_s, h_s, w_s = support_feat.shape
        if b_s != b or c_s != c or h_s != h or w_s != w:
            raise ValueError(
                f"Shape mismatch between query_feat {tuple(query_feat.shape)} and "
                f"support_feat {tuple(support_feat.shape)}."
            )

        # Broadcast query to (B, N, C, H, W) and concatenate with support -> (B, N, 2C, H, W)
        q_exp = query_feat.unsqueeze(1).expand(b, n_shots, c, h, w)
        pair = torch.cat([q_exp, support_feat], dim=2).reshape(b * n_shots, 2 * c, h, w)

        z = self.pair_conv(pair)  # (B*N, C, H, W)

        if self.avg_mode == "channel":
            pooled = z.mean(dim=1, keepdim=True)  # (B*N, 1, H, W)
            weights = self.sigmoid(self.attn_conv(pooled)).view(b, n_shots, 1, h, w)
        else:
            pooled = z.mean(dim=(-2, -1), keepdim=True)  # (B*N, C, 1, 1)
            weights = self.sigmoid(self.attn_conv(pooled)).view(b, n_shots, c, 1, 1)

        u = (weights * support_feat).sum(dim=1)  # (B, C, H, W)
        if self.normalize_support_sum and n_shots > 0:
            u = u / float(n_shots)

        return self.out_proj(u)
