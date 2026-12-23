
"""
Random seeding utilities for reproducible experiments.
"""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """
    Set random seeds across Python, NumPy and PyTorch.

    Args:
        seed: Non-negative integer used as the random seed.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    # Python random module
    random.seed(seed)

    # NumPy random generator
    np.random.seed(seed)

    # PyTorch CPU random generator
    torch.manual_seed(seed)

    # PyTorch CUDA random generators, if CUDA is available
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
