"""Reproducibility helpers: seeding every source of randomness.

Training a neural network involves several independent random number
generators (RNGs):

- Python's `random` module (used by some libraries for shuffling);
- NumPy (splits, augmentation, random feature extraction);
- PyTorch (weight initialization, dropout, DataLoader shuffling).

`set_seed` fixes all of them at once and returns a `torch.Generator`
so that DataLoader shuffling can be made reproducible too.

Note on determinism: even with all seeds fixed, GPU operations (cuDNN)
may pick different algorithms between runs. We force cuDNN into
deterministic mode, at a small speed cost. Bitwise-exact reproducibility
across different hardware is still not guaranteed.
"""

import random

import numpy as np
import torch

# Default seed used across the project. Picked once, used everywhere,
# so that all phases (baselines, RNN, hyperparameter study) share the
# same train/validation split and comparable runs.
DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> torch.Generator:
    """Seed every RNG used in the project and return a torch Generator.

    Call this once at the start of every training script or notebook
    cell that trains a model:

        generator = set_seed(42)
        loader = DataLoader(dataset, batch_size=32, shuffle=True,
                            generator=generator)

    The returned generator must be passed to every DataLoader that
    shuffles (train loaders), otherwise batch order stays random even
    though the weights are reproducible.

    Args:
        seed: the integer seed. Defaults to DEFAULT_SEED (42).

    Returns:
        A torch.Generator seeded with the same value, to pass to
        DataLoader(generator=...).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # cuDNN's autotuner benchmarks several algorithms and picks the
    # fastest, which can vary between runs. Force deterministic
    # algorithms instead (small speed cost, reproducible results).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
