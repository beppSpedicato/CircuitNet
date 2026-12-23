"""Importance Sampling-Based Meta-Learning task sampler (stdlib only).

Implements URoute Algorithm 1 & Eq. (15) with two deliberate stability fixes:
  1. Non-recursive probability mixing: computes normalized scores ``p_tilde_t``
     fresh from each task's rolling history of the ``history_len`` most recent
     *unweighted* losses, then applies ``p_t = (1 - gamma) * p_tilde_t + gamma / n``.
  2. Normalized importance weight ``w_t = 1 / (n * p_t)`` so ``E_{t~p_t}[w_t] = 1``,
     preserving effective learning rate across episodic and importance modes.
"""

from collections import deque
import math
import random
from typing import Deque, Dict, List


class TaskImportanceSampler:
    def __init__(
        self,
        task_names: List[str],
        mode: str = "importance",
        gamma: float = 0.01,
        history_len: int = 10,
        score_mode: str = "rms",
        seed: int = 42,
        eps: float = 1e-12,
    ) -> None:
        if not task_names:
            raise ValueError("task_names must be non-empty")
        if mode not in ("importance", "episodic"):
            raise ValueError(f"mode must be 'importance' or 'episodic', got {mode!r}")
        if score_mode not in ("rms", "mean"):
            raise ValueError(f"score_mode must be 'rms' or 'mean', got {score_mode!r}")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {history_len}")

        self.task_names = list(task_names)
        self.num_tasks = len(self.task_names)
        self.mode = mode
        self.gamma = float(gamma)
        self.history_len = int(history_len)
        self.score_mode = score_mode
        self.eps = float(eps)
        self.rng = random.Random(seed)

        self.loss_history: Dict[int, Deque[float]] = {
            i: deque(maxlen=self.history_len) for i in range(self.num_tasks)
        }
        self.probs: List[float] = [1.0 / self.num_tasks] * self.num_tasks

    def _is_warmed_up(self) -> bool:
        return all(
            len(self.loss_history[i]) >= self.history_len
            for i in range(self.num_tasks)
        )

    def _recompute_probs(self) -> None:
        n = self.num_tasks
        if self.mode == "episodic" or not self._is_warmed_up():
            self.probs = [1.0 / n] * n
            return

        scores: List[float] = []
        for i in range(n):
            hist = self.loss_history[i]
            if self.score_mode == "rms":
                s = math.sqrt(sum(v * v for v in hist) / len(hist))
            else:
                s = sum(hist) / len(hist)
            scores.append(max(s, 0.0))

        total = sum(scores)
        if total <= self.eps or not math.isfinite(total):
            self.probs = [1.0 / n] * n
            return

        floor = self.gamma / n
        scale = 1.0 - self.gamma
        probs = [scale * (s / total) + floor for s in scores]
        # Guard against floating-point drift
        prob_sum = sum(probs)
        self.probs = [p / prob_sum for p in probs]

    def update(self, task_idx: int, raw_loss: float) -> None:
        """Record an *unweighted* scalar task loss and refresh sampling probs."""
        if not (0 <= task_idx < self.num_tasks):
            raise IndexError(f"task_idx {task_idx} out of range [0, {self.num_tasks})")
        val = float(raw_loss)
        if not math.isfinite(val):
            return
        self.loss_history[task_idx].append(val)
        self._recompute_probs()

    def sample_tasks(self, batch_size: int) -> List[int]:
        """Draw ``batch_size`` task indices according to ``self.probs``."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        return self.rng.choices(
            population=list(range(self.num_tasks)),
            weights=self.probs,
            k=batch_size,
        )

    def get_weight(self, task_idx: int) -> float:
        """Return normalized importance weight so ``E_{t~p_t}[w_t] = 1``."""
        if not (0 <= task_idx < self.num_tasks):
            raise IndexError(f"task_idx {task_idx} out of range [0, {self.num_tasks})")
        if self.mode == "episodic":
            return 1.0
        p = max(self.probs[task_idx], self.eps)
        return 1.0 / (self.num_tasks * p)

    def get_probs_dict(self) -> Dict[str, float]:
        return {name: self.probs[i] for i, name in enumerate(self.task_names)}

    def get_mean_losses_dict(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for i, name in enumerate(self.task_names):
            hist = self.loss_history[i]
            out[name] = (sum(hist) / len(hist)) if hist else 0.0
        return out

    def state_dict(self) -> dict:
        return {
            "task_names": list(self.task_names),
            "mode": self.mode,
            "gamma": self.gamma,
            "history_len": self.history_len,
            "score_mode": self.score_mode,
            "eps": self.eps,
            "probs": list(self.probs),
            "loss_history": {str(i): list(self.loss_history[i]) for i in range(self.num_tasks)},
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["task_names"] != self.task_names:
            raise ValueError(
                f"Task mismatch when restoring sampler: "
                f"{state['task_names']} != {self.task_names}"
            )
        self.mode = state["mode"]
        self.gamma = float(state["gamma"])
        self.history_len = int(state["history_len"])
        self.score_mode = state["score_mode"]
        self.eps = float(state["eps"])
        self.loss_history = {
            i: deque(state["loss_history"][str(i)], maxlen=self.history_len)
            for i in range(self.num_tasks)
        }
        self.probs = list(state["probs"])
        if "rng_state" in state:
            self.rng.setstate(state["rng_state"])
