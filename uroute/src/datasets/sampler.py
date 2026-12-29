"""Importance sampling manager for multi-design meta-training tasks."""

from __future__ import annotations

import collections
import math
from typing import Any, Deque, Dict, List, Sequence, Tuple

import numpy as np
import torch


class ImportanceSamplingTaskManager:
    """Maintains per-task loss history buffers and samples tasks proportional to RMS loss.

    For each task ``t`` in ``{1..n}`` with history buffer ``B_t`` of length up to ``H``:
    - During warmup (``iteration <= warmup_iters``) or when disabled or any buffer is empty,
      probabilities are uniform ``1 / n``.
    - Otherwise:
        ``s_t = sqrt(mean(l^2 for l in B_t))``
        ``p_t_raw = s_t / sum_j(s_j)``
        ``p_t = (1 - gamma) * p_t_raw + gamma / n``
    """

    def __init__(
        self,
        design_names: Sequence[str],
        enabled: bool = True,
        history_size: int = 10,
        gamma: float = 0.01,
        warmup_iters: int = 100,
        seed: int = 42,
    ) -> None:
        self.design_names: List[str] = list(design_names)
        if not self.design_names:
            raise ValueError("design_names must be non-empty.")
        self.enabled = bool(enabled)
        self.history_size = int(history_size)
        self.gamma = float(gamma)
        self.warmup_iters = int(warmup_iters)
        self._rng = np.random.default_rng(int(seed))

        if self.history_size <= 0:
            raise ValueError(f"history_size must be positive, got {self.history_size}.")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}.")

        self.history: Dict[str, Deque[float]] = {
            name: collections.deque(maxlen=self.history_size) for name in self.design_names
        }

    def get_probabilities(self, iteration: int) -> np.ndarray:
        """Compute current sampling distribution ``p`` over ``design_names``."""
        n = len(self.design_names)
        uniform = np.full(n, 1.0 / n, dtype=np.float64)

        if not self.enabled or iteration <= self.warmup_iters:
            return uniform

        if any(len(self.history[name]) == 0 for name in self.design_names):
            return uniform

        rms_scores = np.empty(n, dtype=np.float64)
        for idx, name in enumerate(self.design_names):
            losses = np.asarray(self.history[name], dtype=np.float64)
            rms_scores[idx] = math.sqrt(float(np.mean(losses ** 2)))

        total = float(rms_scores.sum())
        if total <= 0.0 or not math.isfinite(total):
            return uniform

        p_raw = rms_scores / total
        p = (1.0 - self.gamma) * p_raw + (self.gamma / n)
        p /= p.sum()
        return p

    def get_probability_dict(self, iteration: int) -> Dict[str, float]:
        """Return ``{design_name: p_t}`` mapping for logging."""
        probs = self.get_probabilities(iteration)
        return {name: float(prob) for name, prob in zip(self.design_names, probs)}

    def sample_tasks(self, num_tasks: int, iteration: int) -> List[Tuple[str, float]]:
        """Sample ``num_tasks`` designs from ``Categorical(p)`` with their probabilities."""
        probs = self.get_probabilities(iteration)
        indices = self._rng.choice(len(self.design_names), size=int(num_tasks), replace=True, p=probs)
        return [(self.design_names[int(i)], float(probs[int(i)])) for i in indices]

    def update(self, design_name: str, loss_value: float) -> None:
        """Append the latest scalar loss for ``design_name`` to its history deque."""
        val = float(loss_value)
        if math.isfinite(val):
            self.history[design_name].append(val)

    def compute_weighted_loss(
        self,
        task_losses: Sequence[torch.Tensor],
        task_probs: Sequence[float],
    ) -> torch.Tensor:
        """Compute importance-weighted batch loss ``mean_t(L_t / p_t)`` (or unweighted if disabled)."""
        if not task_losses:
            raise ValueError("task_losses must be non-empty.")
        if len(task_losses) != len(task_probs):
            raise ValueError("task_losses and task_probs must have the same length.")

        if not self.enabled:
            return torch.stack(list(task_losses)).mean()

        weighted = [loss / max(float(prob), 1e-12) for loss, prob in zip(task_losses, task_probs)]
        return torch.stack(weighted).mean()

    def state_dict(self) -> Dict[str, Any]:
        """Serialize loss history buffers and parameters for checkpointing."""
        return {
            "design_names": list(self.design_names),
            "history_size": self.history_size,
            "gamma": self.gamma,
            "warmup_iters": self.warmup_iters,
            "enabled": self.enabled,
            "history": {name: list(buf) for name, buf in self.history.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore loss history buffers from a checkpoint."""
        saved_history = state.get("history", {})
        for name in self.design_names:
            if name in saved_history:
                self.history[name] = collections.deque(
                    [float(v) for v in saved_history[name]],
                    maxlen=self.history_size,
                )
