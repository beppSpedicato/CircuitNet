"""URoute hierarchical encoder-decoder with Cross-Matching Modules.

Implements the architecture described in:
  Z. Lin, Y. Lin, G. Liu, and G. Du, "URoute: Universal Routability Prediction,"
  IEEE TCAD, Vol. 45, No. 7, July 2026 (Fig. 4, Section IV.B Eqs. 11-14, VI.A.1).
"""

from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_state_dict(module, state_dict, strict=False, logger=None):
    """Load state dict with diagnostics (matches drc_prediction/models/routenet.py)."""
    unexpected_keys = []
    all_missing_keys = []
    err_msg = []

    metadata = getattr(state_dict, "_metadata", None)
    state_dict = state_dict.copy()
    if metadata is not None:
        state_dict._metadata = metadata

    def load(mod, prefix=""):
        local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})
        mod._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            True,
            all_missing_keys,
            unexpected_keys,
            err_msg,
        )
        for name, child in mod._modules.items():
            if child is not None:
                load(child, prefix + name + ".")

    load(module)
    missing_keys = [k for k in all_missing_keys if "num_batches_tracked" not in k]

    if unexpected_keys:
        err_msg.append(
            f'unexpected key in source state_dict: {", ".join(unexpected_keys)}\n'
        )
    if missing_keys:
        err_msg.append(
            f'missing keys in source state_dict: {", ".join(missing_keys)}\n'
        )

    if err_msg:
        err_msg.insert(0, "The model and loaded state dict do not match exactly\n")
        msg = "\n".join(err_msg)
        if strict:
            raise RuntimeError(msg)
        if logger is not None:
            logger.warning(msg)
        else:
            print(msg)
    return missing_keys


class ResBlock(nn.Module):
    """Residual convolutional block with ReLU activations (no BatchNorm)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
        )
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.main(x) + self.shortcut(x), inplace=True)


class CrossMatchingModule(nn.Module):
    """Cross-matching task adaptation module (URoute Fig. 4 right, Eqs. 12-14).

    Given query feature ``x`` of shape ``(B, C, H, W)`` and support set features
    ``S`` of shape ``(B, N, C, H, W)``:
      - Eq. (12): ``z_i = ReLU(Conv3x3(cat([x, s_i], dim=1)))``
      - Eq. (13): ``w_i = Sigmoid(Conv7x7(AvgChannel(z_i)))``, ``u = agg_i(w_i * s_i)``
      - Eq. (14): ``y = ReLU(Conv1x1(u))``
    """

    def __init__(self, channels: int = 64, support_agg: str = "mean") -> None:
        super().__init__()
        if support_agg not in ("mean", "sum"):
            raise ValueError(
                f"support_agg must be 'mean' or 'sum', got {support_agg!r}"
            )
        self.channels = channels
        self.support_agg = support_agg
        self.conv_z = nn.Conv2d(
            2 * channels, channels, kernel_size=3, stride=1, padding=1, bias=True
        )
        self.conv_u = nn.Conv2d(1, 1, kernel_size=7, stride=1, padding=3, bias=True)
        self.conv_y = nn.Conv2d(
            channels, channels, kernel_size=1, stride=1, padding=0, bias=True
        )

    def forward(self, query_feat: torch.Tensor, support_feat: torch.Tensor) -> torch.Tensor:
        b, n, c, h, w = support_feat.shape
        q_exp = query_feat.unsqueeze(1).expand(-1, n, -1, -1, -1)
        cat_xs = torch.cat([q_exp, support_feat], dim=2).reshape(b * n, 2 * c, h, w)

        z = F.relu(self.conv_z(cat_xs), inplace=True)
        z_avg = z.mean(dim=1, keepdim=True)
        weights = torch.sigmoid(self.conv_u(z_avg)).reshape(b, n, 1, h, w)

        weighted = weights * support_feat
        u = weighted.mean(dim=1) if self.support_agg == "mean" else weighted.sum(dim=1)
        return F.relu(self.conv_y(u), inplace=True)


class URoute(nn.Module):
    """URoute few-shot dense routability predictor.

    Args:
        in_channels: Number of input chip feature channels (default 4 for URoute).
        out_channels: Number of target prediction channels (default 1 for DRC).
        base_channels: Channel width across all encoder/decoder levels (default 64).
        num_levels: Number of hierarchical encoder/decoder levels (default 4).
        support_agg: Aggregation across support shots: 'mean' (shot-invariant
            default) or 'sum' (literal Eq. 13).
        out_activation: Final activation: 'none' (default linear head), 'relu',
            or 'sigmoid'.
        downsample_first: If False (default), match at (H, H/2, H/4, H/8);
            if True, downsample before each encoder block to match at
            (H/2, H/4, H/8, H/16) and upsample back to (H, W) before out_conv.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        base_channels: int = 64,
        num_levels: int = 4,
        support_agg: str = "mean",
        out_activation: str = "none",
        downsample_first: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        if num_levels < 1:
            raise ValueError(f"num_levels must be >= 1, got {num_levels}")
        if out_activation not in ("none", "relu", "sigmoid"):
            raise ValueError(
                f"out_activation must be 'none', 'relu', or 'sigmoid', got {out_activation!r}"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.num_levels = num_levels
        self.support_agg = support_agg
        self.out_activation = out_activation
        self.downsample_first = bool(downsample_first)

        # Input embedding layers
        self.query_embed = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.support_embed = nn.Sequential(
            nn.Conv2d(
                in_channels + out_channels,
                base_channels,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
            nn.ReLU(inplace=True),
        )

        # Separate hierarchical encoders for query and support set
        self.query_encoders = nn.ModuleList(
            [ResBlock(base_channels, base_channels) for _ in range(num_levels)]
        )
        self.support_encoders = nn.ModuleList(
            [ResBlock(base_channels, base_channels) for _ in range(num_levels)]
        )

        # Cross-matching modules at every level
        self.cross_matchers = nn.ModuleList(
            [
                CrossMatchingModule(channels=base_channels, support_agg=support_agg)
                for _ in range(num_levels)
            ]
        )

        # Hierarchical fusion decoder (index 0 = finest, num_levels-1 = deepest)
        self.decoders = nn.ModuleList()
        for level in range(num_levels):
            if level == num_levels - 1:
                self.decoders.append(ResBlock(base_channels, base_channels))
            else:
                self.decoders.append(ResBlock(2 * base_channels, base_channels))

        # Final 1x1 prediction head
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1, bias=True)

    @staticmethod
    def _downsample(x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            x,
            scale_factor=0.5,
            mode="bilinear",
            align_corners=False,
            recompute_scale_factor=False,
        )

    def forward(
        self,
        query_x: torch.Tensor,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            query_x: ``(B, C_in, H, W)``
            support_x: ``(B, N, C_in, H, W)``
            support_y: ``(B, N, C_out, H, W)``

        Returns:
            Predicted routability map of shape ``(B, C_out, H, W)``.
        """
        if query_x.ndim != 4:
            raise ValueError(f"query_x must be 4D (B, C, H, W), got {query_x.shape}")
        if support_x.ndim != 5 or support_y.ndim != 5:
            raise ValueError(
                f"support_x/support_y must be 5D (B, N, C, H, W), "
                f"got {support_x.shape} and {support_y.shape}"
            )

        b, n, _, h, w = support_x.shape
        support_xy = torch.cat([support_x, support_y], dim=2).reshape(
            b * n, self.in_channels + self.out_channels, h, w
        )

        q_feat = self.query_embed(query_x)
        s_feat = self.support_embed(support_xy)

        cm_feats = []
        for level in range(self.num_levels):
            if self.downsample_first:
                q_feat = self._downsample(q_feat)
                s_feat = self._downsample(s_feat)

            q_feat = self.query_encoders[level](q_feat)
            s_feat = self.support_encoders[level](s_feat)

            _, c, hl, wl = s_feat.shape
            s_feat_5d = s_feat.reshape(b, n, c, hl, wl)
            cm_feats.append(self.cross_matchers[level](q_feat, s_feat_5d))

            if (not self.downsample_first) and (level < self.num_levels - 1):
                q_feat = self._downsample(q_feat)
                s_feat = self._downsample(s_feat)

        d = self.decoders[self.num_levels - 1](cm_feats[self.num_levels - 1])
        for level in range(self.num_levels - 2, -1, -1):
            cm_l = cm_feats[level]
            d = F.interpolate(
                d, size=cm_l.shape[-2:], mode="bilinear", align_corners=False
            )
            d = self.decoders[level](torch.cat([d, cm_l], dim=1))

        if d.shape[-2:] != (h, w):
            d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)

        out = self.out_conv(d)
        if self.out_activation == "relu":
            out = F.relu(out)
        elif self.out_activation == "sigmoid":
            out = torch.sigmoid(out)
        return out

    def init_weights(
        self, pretrained: Optional[str] = None, strict: bool = True, **kwargs
    ) -> None:
        if isinstance(pretrained, str):
            print(f"===> Loading pretrained model from {pretrained}")
            ckpt = torch.load(pretrained, map_location="cpu")
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            new_dict = OrderedDict((k, v) for k, v in state.items())
            load_state_dict(self, new_dict, strict=strict, logger=None)
        elif pretrained is None:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)
        else:
            raise TypeError("'pretrained' must be a str or None.")
