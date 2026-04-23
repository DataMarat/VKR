"""
Randomness control utilities.

Goal: reproducible experiments.
"""

from __future__ import annotations

import os
import random
import numpy as np
import torch  # type: ignore


def set_global_seed(seed: int) -> None:
    if not isinstance(seed, int):
        raise TypeError("seed must be int")

    random.seed(seed)
    np.random.seed(seed)

    # Torch is optional at runtime in some deployments; import lazily.
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
        torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
    except Exception:
        # keep seed control best-effort
        pass

    # Some libs respect PYTHONHASHSEED only at process start, but set anyway.
    os.environ["PYTHONHASHSEED"] = str(seed)
    