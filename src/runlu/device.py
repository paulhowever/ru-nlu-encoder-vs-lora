"""Device choice, seeding and memory readings shared by training and measurement."""

import random

import numpy as np
import torch


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def gpu_memory_gib(device: torch.device) -> float | None:
    """Memory the driver holds for this process now (MPS has no peak counter)."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if device.type == "cuda":
        return torch.cuda.max_memory_reserved() / 2**30
    return None


CACHE_LIMIT_GIB = 4.0


def release_cache(device: torch.device, limit_gib: float = CACHE_LIMIT_GIB) -> None:
    """Give cached blocks back to the system once the process holds more than the limit.

    MPS keeps freed blocks for reuse, and batches of many different widths make it keep
    more and more of them, until a machine with little memory starts to swap.
    """
    if device.type == "mps" and torch.mps.driver_allocated_memory() > limit_gib * 2**30:
        torch.mps.empty_cache()
