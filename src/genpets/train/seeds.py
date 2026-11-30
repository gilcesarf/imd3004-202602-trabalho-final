"""Fijacion de semillas."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def derive_seed(base: int, *parts: int) -> int:
    s = base
    for p in parts:
        s = (s * 1000003 + int(p)) % (2**31 - 1)
    return int(s)
