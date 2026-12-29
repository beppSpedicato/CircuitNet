"""URoute architecture: Query/Support Encoders, Cross-Matching, and U-Net Decoder."""

from __future__ import annotations

from typing import Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ResBlock
from .cross_matching import CrossMatchingModule


class URoute(nn.Module):
    """Few-shot meta-learning architecture for cross-design DRC prediction."""

    def __init__(
        self,
        in_channels_query: int = 4,
        in_channels_support: int = 5,
        hidden_channels: int = 64,
        num_levels: int = 4,
        norm_type: str = "groupnorm",
        num_groups: int = 8,
        cross_matching_avg: str = "channel",
        normalize_support_sum: bool = True,
        final_activation: str = "clamp",
    ) -> None:
        super().__init__()
        self.in_channels_query = int(in_channels_query)
        self.in_channels_support = int(in_channels_support)
        self.hidden_channels = int(hidden_channels)
        self.num_levels = int(num_levels)
        self.norm_type = str(norm_type)
        self.num_groups = int(num_groups)
        self.cross_matching_avg = str(cross_matching_avg)
        self.normalize_support_sum = bool(normalize_support_sum)
        self.final_activation = str(final_activation).strip().lower()

        if self.num_levels < 1:
            raise ValueError(f"num_levels must be >= 1, got {self.num_levels}.")
        if self.final_activation not in ("clamp", "sigmoid", "none"):
            raise ValueError(
                f"Unsupported final_activation={final_activation!r}. "
                "Expected 'clamp', 'sigmoid', or 'none'."
            )

        c = self.hidden_channels

        # Initial embeddings
        self.embed_query = nn.Conv2d(self.in_channels_query, c, kernel_size=3, padding=1, bias=True)
        self.embed_support = nn.Conv2d(
            self.in_channels_support, c, kernel_size=3, padding=1, bias=True
        )

        # Multi-scale Query & Support encoders (weights shared across N support shots)
        self.query_blocks = nn.ModuleList(
            [
                ResBlock(c, c, norm_type=self.norm_type, num_groups=self.num_groups)
                for _ in range(self.num_levels)
            ]
        )
        self.support_blocks = nn.ModuleList(
            [
                ResBlock(c, c, norm_type=self.norm_type, num_groups=self.num_groups)
                for _ in range(self.num_levels)
            ]
        )

        # Independent Cross-Matching Module per scale level
        self.cross_matching = nn.ModuleList(
            [
                CrossMatchingModule(
                    channels=c,
                    avg_mode=self.cross_matching_avg,
                    normalize_support_sum=self.normalize_support_sum,
                )
                for _ in range(self.num_levels)
            ]
        )

        # Decoder fusion blocks: Fusion_{num_levels} ... Fusion_1
        # Indexed in bottom-up order: index 0 -> finest level (level 1), index L-1 -> coarsest level (level L)
        self.fusion_blocks = nn.ModuleList(
            [
                ResBlock(2 * c, c, norm_type=self.norm_type, num_groups=self.num_groups)
                for _ in range(self.num_levels)
            ]
        )

        # Prediction head
        self.out_conv = nn.Conv2d(c, 1, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    @classmethod
    def from_config(cls, model_cfg: Any) -> "URoute":
        """Instantiate ``URoute`` from a Hydra/OmegaConf model config node."""
        return cls(
            in_channels_query=int(model_cfg.in_channels_query),
            in_channels_support=int(model_cfg.in_channels_support),
            hidden_channels=int(model_cfg.hidden_channels),
            num_levels=int(model_cfg.num_levels),
            norm_type=str(model_cfg.norm_type),
            num_groups=int(model_cfg.num_groups),
            cross_matching_avg=str(model_cfg.cross_matching_avg),
            normalize_support_sum=bool(model_cfg.normalize_support_sum),
            final_activation=str(model_cfg.final_activation),
        )

    def _encode_query(self, query: torch.Tensor) -> List[torch.Tensor]:
        features: List[torch.Tensor] = []
        x = self.embed_query(query)
        for level, block in enumerate(self.query_blocks):
            if level > 0:
                x = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
            x = block(x)
            features.append(x)
        return features

    def _encode_support(self, support: torch.Tensor) -> List[torch.Tensor]:
        b, n_shots, c_in, h, w = support.shape
        x = support.reshape(b * n_shots, c_in, h, w)
        x = self.embed_support(x)

        features: List[torch.Tensor] = []
        for level, block in enumerate(self.support_blocks):
            if level > 0:
                x = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
            x = block(x)
            _, c_feat, h_l, w_l = x.shape
            features.append(x.view(b, n_shots, c_feat, h_l, w_l))
        return features

    def forward(
        self,
        query: torch.Tensor,
        support: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            query: Tensor of shape ``(B, in_channels_query, H, W)``.
            support: Tensor of shape ``(B, N, in_channels_support, H, W)`` or
                ``(1, N, in_channels_support, H, W)`` (broadcasted across ``B``).
        Returns:
            Predicted DRC violation map of shape ``(B, 1, H, W)``.
        """
        if query.ndim != 4:
            raise ValueError(f"Expected query shape (B, C_q, H, W), got {tuple(query.shape)}.")
        if support.ndim != 5:
            raise ValueError(
                f"Expected support shape (B, N, C_s, H, W), got {tuple(support.shape)}."
            )

        b = query.shape[0]
        if support.shape[0] == 1 and b > 1:
            support = support.expand(b, -1, -1, -1, -1)
        elif support.shape[0] != b:
            raise ValueError(
                f"Batch size mismatch: query has B={b}, support has B={support.shape[0]}."
            )

        q_feats = self._encode_query(query)
        s_feats = self._encode_support(support)

        cm_feats: List[torch.Tensor] = [
            cm(q_f, s_f) for cm, q_f, s_f in zip(self.cross_matching, q_feats, s_feats)
        ]

        # Bottom-up decoder starting from coarsest level (num_levels - 1) down to level 0
        top_idx = self.num_levels - 1
        d = self.fusion_blocks[top_idx](torch.cat([q_feats[top_idx], cm_feats[top_idx]], dim=1))

        for level in range(top_idx - 1, -1, -1):
            target_hw = cm_feats[level].shape[-2:]
            d_up = F.interpolate(d, size=target_hw, mode="bilinear", align_corners=False)
            d = self.fusion_blocks[level](torch.cat([d_up, cm_feats[level]], dim=1))

        out = self.out_conv(d)

        if self.final_activation == "sigmoid":
            out = self.sigmoid(out)
        elif self.final_activation == "clamp" and not self.training:
            # Clamp only during eval/inference so training gradients do not vanish
            out = out.clamp(0.0, 1.0)

        return out
