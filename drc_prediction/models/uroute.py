# Copyright 2022 CircuitNet. All rights reserved.
# Adapted from URoute: Universal Routability Prediction (IEEE TCAD 2026).

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .routenet import load_state_dict


def _uroute_init_weights(module: nn.Module) -> None:
    """Kaiming normal initialization suited for unnormalized ReLU residual blocks."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)


class ResBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.conv1(x), inplace=True)
        out = self.conv2(out)
        return F.relu(out + residual, inplace=True)


class EncoderLevel(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 64, downsample: bool = True):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.res = ResBlock2D(out_ch)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = F.relu(self.embed(x), inplace=True)
        feat = self.res(feat)
        if self.downsample:
            next_x = F.interpolate(
                feat, scale_factor=0.5, mode="bilinear", align_corners=False
            )
        else:
            next_x = feat
        return feat, next_x


class CrossMatchingModule(nn.Module):
    """Implements URoute Cross-Matching (Eq. 12-14, Fig. 4)."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.conv_z = nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1)
        self.conv_u = nn.Conv2d(dim, dim, kernel_size=7, padding=3)
        self.proj_y = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, query: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        # query:   [B, C, H, W]
        # support: [B, N, C, H, W]
        batch_size, n_shots, c, h, w = support.shape
        q_exp = query.unsqueeze(1).expand(-1, n_shots, -1, -1, -1)

        pair = torch.cat([q_exp, support], dim=2).reshape(-1, c * 2, h, w)
        z = F.relu(self.conv_z(pair), inplace=True)

        pooled = F.avg_pool2d(z, kernel_size=3, stride=1, padding=1)
        attn = torch.sigmoid(self.conv_u(pooled)).reshape(batch_size, n_shots, c, h, w)

        u = (attn * support).sum(dim=1)
        return F.relu(self.proj_y(u), inplace=True)


class DecoderFusionLevel(nn.Module):
    def __init__(self, match_ch: int = 64, prev_ch: int = 64, out_ch: int = 64):
        super().__init__()
        self.fuse_conv = nn.Conv2d(match_ch + prev_ch, out_ch, kernel_size=3, padding=1)
        self.res = ResBlock2D(out_ch)

    def forward(
        self, match_feat: torch.Tensor, prev_feat: torch.Tensor | None
    ) -> torch.Tensor:
        if prev_feat is not None:
            upsampled = F.interpolate(
                prev_feat,
                size=match_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            x = torch.cat([match_feat, upsampled], dim=1)
        else:
            x = match_feat
        x = F.relu(self.fuse_conv(x), inplace=True)
        return self.res(x)


class URouteNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        feature_channels: int | None = None,
        hidden_dim: int = 64,
        num_levels: int = 4,
        use_adapter_to_4ch: bool = False,
        **kwargs,
    ):
        super().__init__()
        eff_in = feature_channels if feature_channels is not None else in_channels
        self.in_channels = int(eff_in)
        self.hidden_dim = int(hidden_dim)
        self.num_levels = int(num_levels)
        self.use_adapter = bool(use_adapter_to_4ch) and self.in_channels != 4

        if self.use_adapter:
            self.adapter = nn.Conv2d(self.in_channels, 4, kernel_size=1)
            eff_channels = 4
        else:
            self.adapter = None
            eff_channels = self.in_channels

        self.query_encoders = nn.ModuleList()
        self.support_encoders = nn.ModuleList()
        self.matchers = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for lvl in range(self.num_levels):
            q_in = eff_channels if lvl == 0 else self.hidden_dim
            s_in = (eff_channels + 1) if lvl == 0 else self.hidden_dim
            do_downsample = lvl < self.num_levels - 1
            self.query_encoders.append(
                EncoderLevel(q_in, self.hidden_dim, downsample=do_downsample)
            )
            self.support_encoders.append(
                EncoderLevel(s_in, self.hidden_dim, downsample=do_downsample)
            )
            self.matchers.append(CrossMatchingModule(self.hidden_dim))
            prev_ch = 0 if lvl == self.num_levels - 1 else self.hidden_dim
            self.decoders.append(
                DecoderFusionLevel(self.hidden_dim, prev_ch, self.hidden_dim)
            )

        self.out_conv = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)

    def forward(
        self,
        query_x: torch.Tensor,    # [B, C_in, H, W]
        support_x: torch.Tensor,  # [B, N, C_in, H, W]
        support_y: torch.Tensor,  # [B, N, 1, H, W]
    ) -> torch.Tensor:
        batch_size, n_shots, _, h, w = support_x.shape

        if self.adapter is not None:
            query_x = self.adapter(query_x)
            support_x = self.adapter(support_x.reshape(batch_size * n_shots, -1, h, w))
            support_x = support_x.reshape(batch_size, n_shots, -1, h, w)

        support_inp = torch.cat([support_x, support_y], dim=2).reshape(
            batch_size * n_shots, -1, h, w
        )

        q_curr = query_x
        s_curr = support_inp
        level_matches = []

        for lvl in range(self.num_levels):
            q_feat, q_curr = self.query_encoders[lvl](q_curr)
            s_feat, s_curr = self.support_encoders[lvl](s_curr)
            _, c_lvl, h_lvl, w_lvl = q_feat.shape
            s_feat_grouped = s_feat.reshape(batch_size, n_shots, c_lvl, h_lvl, w_lvl)
            matched = self.matchers[lvl](q_feat, s_feat_grouped)
            level_matches.append(matched)

        prev_dec = None
        for lvl in reversed(range(self.num_levels)):
            prev_dec = self.decoders[lvl](level_matches[lvl], prev_dec)

        return torch.sigmoid(self.out_conv(prev_dec))

    def init_weights(self, pretrained: str | None = None, strict: bool = True, **kwargs) -> None:
        if isinstance(pretrained, str):
            print(f"===> Loading pretrained model from {pretrained}")
            ckpt = torch.load(pretrained, map_location="cpu")
            weight = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            new_dict = OrderedDict((k, v) for k, v in weight.items())
            load_state_dict(self, new_dict, strict=strict, logger=None)
        elif pretrained is None:
            _uroute_init_weights(self)
        else:
            raise TypeError("'pretrained' must be a str or None.")
