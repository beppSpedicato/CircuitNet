# URoute: Generalized Adaptation & Implementation Guide

> **Target Audience:** AI Coding Agents (e.g., Antigravity) & ML Engineers\
> **Reference Paper:** *URoute: Universal Routability Prediction* (IEEE TCAD, Vol. 45, No. 7, July 2026)\
> **Purpose:** Provide self-contained, generalized guidelines to adapt an existing routability / DRC prediction pipeline to the URoute few-shot meta-learning architecture with arbitrary input feature channels $C_{in}$.

---

## 1. Core Architectural Overview

URoute frames routability and DRC violation prediction as a **universal few-shot dense prediction problem** over a 2D spatial grid of size $W \times H$ (e.g., $256 \times 256$ tiles).

Instead of learning a fixed mapping $X \rightarrow Y$ per design/task, the model learns a conditional mapping:

$$
\hat{Y} = \mathcal{F}_{\theta}(X_{\mathcal{T}}, \mathcal{S}_{\mathcal{T}}), \quad \mathcal{S}_{\mathcal{T}} = \{(X^i, Y^i)\}_{i=1}^{N}
$$

* **Query Input ($X_{\mathcal{T}}$):** Tensor of shape `[B, C_in, H, W]` containing the physical/placement feature maps of the unlabeled target chip.
* **Support Set ($\mathcal{S}_{\mathcal{T}}$):** $N$ labeled examples from the *same* RTL design or task. Each support feature map $X^i$ (`[B, N, C_in, H, W]`) is concatenated along the channel dimension with its normalized ground-truth label $Y^i$ (`[B, N, 1, H, W]`), producing a support input of shape `[B * N, C_in + 1, H, W]`.
* **Hidden Representation:** 4 hierarchical encoder-decoder levels with a uniform channel width (`hidden_dim = 64`), residual convolutional blocks, `ReLU` activations, and bilinear upsampling/downsampling.
* **Task Adaptation:** A **Cross-Matching Module** at every encoder level computes attention-weighted combinations of support embeddings conditioned on query embeddings.
* **Output ($\hat{Y}$):** Dense prediction map of shape `[B, 1, H, W]` normalized to $[0, 1]$ via `Sigmoid` (matching min-max normalized targets).

---

In the original paper, $C_{in} = 4$ (`RUDY`, `PinRUDY`, `MacroRegion`, `CellDensity`). Because the architecture is fully convolutional and uniform across levels 1–3, **only level 0 of the two encoders depends on $C_{in}$**:

| Component | Original ($C_{in} = 4$) | Generalized ($C_{in}$ channels) | Notes |
| :--- | :--- | :--- | :--- |
| **Query Encoder (Level 0)** | `in_ch = 4` | `in_ch = C_in` | Outputs `hidden_dim` (64) |
| **Support Encoder (Level 0)** | `in_ch = 5` ($4 + 1$) | `in_ch = C_in + 1` | $C_{in}$ features + 1 label map |
| **Encoder Levels 1–3** | `in_ch = 64` | `in_ch = 64` | Unchanged |
| **Cross-Matching Modules** | `dim = 64` | `dim = 64` | Unchanged |
| **Decoder Fusion Pyramid** | `dim = 64` | `dim = 64` | Unchanged |
| **Prediction Head** | `64 -> 1` | `64 -> 1` | Unchanged |

### Option A vs. Option B when adapting an existing codebase

* **Option A (Recommended — Native Channel Extension):** Instantiate `URouteDRCNet(feature_channels=C_in)`. Trains cleanly from scratch and preserves all inter-channel interactions.
* **Option B (Adapter Layer — Pretrained Backbone Reuse):** If reusing weights pretrained on $C_{in} = 4$, prepend a shared `nn.Conv2d(C_in, 4, kernel_size=1)` adapter to both `query_x` and `support_x` *before* concatenating `support_y`.

---

## 3. Generalized PyTorch Model Definition

Drop-in module to add to your repository (e.g., `models/uroute.py`):

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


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
        feature_channels: int = 4,
        hidden_dim: int = 64,
        num_levels: int = 4,
        use_adapter_to_4ch: bool = False,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.use_adapter = use_adapter_to_4ch and feature_channels != 4

        if self.use_adapter:
            self.adapter = nn.Conv2d(feature_channels, 4, kernel_size=1)
            eff_channels = 4
        else:
            self.adapter = None
            eff_channels = feature_channels

        self.query_encoders = nn.ModuleList()
        self.support_encoders = nn.ModuleList()
        self.matchers = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for lvl in range(num_levels):
            q_in = eff_channels if lvl == 0 else hidden_dim
            s_in = (eff_channels + 1) if lvl == 0 else hidden_dim
            self.query_encoders.append(EncoderLevel(q_in, hidden_dim, downsample=True))
            self.support_encoders.append(EncoderLevel(s_in, hidden_dim, downsample=True))
            self.matchers.append(CrossMatchingModule(hidden_dim))
            prev_ch = 0 if lvl == num_levels - 1 else hidden_dim
            self.decoders.append(DecoderFusionLevel(hidden_dim, prev_ch, hidden_dim))

        self.out_conv = nn.Conv2d(hidden_dim, 1, kernel_size=1)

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
```

---

## 4. Step-by-Step Codebase Adaptation Checklist

Use the following sequence when refactoring an existing supervised CNN/UNet pipeline into URoute:

1. **Standardize Tensor Contracts & Normalization**

   * Ensure every sample yields `(x, y)` with `x.shape == (C_in, H, W)` and `y.shape == (1, H, W)`.
   * Apply identical channel ordering across all designs/tasks.
   * Min-max normalize targets $Y$ into $[0, 1]$.
   * Apply consistent per-channel normalization to all $C_{in}$ input features.

2. **Refactor the Dataset / DataLoader for Episodic Sampling**

   * Group samples by **task** (e.g., `(RTL_design, technology_node, chip_type, metric)`).
   * For each task, split samples into disjoint `d_s` (support, 60%), `d_v` (validation, 20%), and `d_t` (query/test, 20%) splits.
   * Each `__getitem__` (or episode sampler) must return:
     * `query_x`: `[C_in, H, W]`
     * `query_y`: `[1, H, W]`
     * `support_x`: `[N, C_in, H, W]` (default `N = 5` during training)
     * `support_y`: `[N, 1, H, W]`
   * Apply data augmentations (rotation, flipping, translation) **separately** to the query and the support set, keeping each $(x^i, y^i)$ pair spatially aligned.

3. **Replace the Model Forward Call**

   * Old supervised pattern: `pred = model(x)`
   * New URoute pattern: `pred = model(query_x, support_x, support_y)`

4. **Implement Importance Sampling-Based Meta-Learning (Algorithm 1)**

   * Maintain a rolling buffer of the last **10 loss values** per training task $t$.
   * Update sampling probabilities $p_t \leftarrow (1 - \gamma) p_t + \gamma / n$ with $\gamma = 0.01$ ($n$ = number of training tasks), where $p_t$ is proportional to the recent task loss magnitude and normalized so $\sum p_t = 1$.
   * Optimize using **AdamW** with weighted MSE loss:

     $$
     L = \frac{1}{WH} \|y - \hat{y}\|_2^2, \quad l = \mathbb{E}_{t \sim p_t}\left[\frac{\mathcal{L}_t}{p_t}\right]
     $$

5. **Adapt Evaluation Metrics**

   * **Congestion tasks:** Compute `NRMS` (lower is better) and `SSIM` (higher is better).
   * **DRC violation tasks:** Compute `AUC` directly on continuous predictions $\hat{Y} \in [0, 1]$, and calibrate a binarization threshold on `d_v` to compute `ACC`, `TPR`, and `F1`.

---

## 5. Verification Smoke Test

Before launching full training, run this minimal check to confirm shapes, gradients, and device compatibility:

```python
def smoke_test(feature_channels: int = 9, n_shots: int = 5, size: int = 256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = URouteNet(feature_channels=feature_channels, hidden_dim=64, num_levels=4).to(device)

    query_x = torch.randn(2, feature_channels, size, size, device=device)
    support_x = torch.randn(2, n_shots, feature_channels, size, size, device=device)
    support_y = torch.rand(2, n_shots, 1, size, size, device=device)
    target_y = torch.rand(2, 1, size, size, device=device)

    pred = model(query_x, support_x, support_y)
    assert pred.shape == (2, 1, size, size), f"Unexpected output shape: {pred.shape}"
    assert 0.0 <= pred.min().item() and pred.max().item() <= 1.0, "Output outside [0, 1]"

    loss = F.mse_loss(pred, target_y)
    loss.backward()
    print(f"[OK] C_in={feature_channels}, N={n_shots}, loss={loss.item():.6f}")
```