"""Deterministic random-seed helper matching drc_prediction/utils/seed.py."""

import random

import numpy as np
import torch


def set_random_seed(seed: int) -> None:
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
