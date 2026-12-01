"""Deterministic, process-independent RNG seeding and stream utilities."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

import numpy as np
import torch

STANDARD_SEED_STREAMS: tuple[str, ...] = (
    "data",
    "synthetic",
    "sim",
    "breeds",
    "ecology",
    "cryobank",
    "validation",
)


def derive_seed(base_seed: int, *labels: str | int) -> int:
    """Derive a deterministic 64-bit integer seed without Python's salted hash()."""
    payload = f"{base_seed}:" + ":".join(map(str, labels))
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0xFFFFFFFF_FFFFFFFF


def make_seed_sequence(base_seed: int, *labels: str | int) -> np.random.SeedSequence:
    """Build a deterministic NumPy SeedSequence from a base seed and optional labels."""
    seed_val = derive_seed(base_seed, *labels) if labels else base_seed
    return np.random.SeedSequence(seed_val)


def make_numpy_rng(seed: int, *labels: str | int) -> np.random.Generator:
    """Create an isolated NumPy Generator seeded deterministically."""
    if labels:
        return np.random.default_rng(make_seed_sequence(seed, *labels))
    return np.random.default_rng(seed)


def spawn_seed_streams(
    base_seed: int,
    names: Sequence[str] = STANDARD_SEED_STREAMS,
) -> dict[str, int]:
    """Spawn independent deterministic integer seed streams for each subsystem."""
    if not names:
        return {}
    children = np.random.SeedSequence(base_seed).spawn(len(names))
    return {
        name: int(child.generate_state(1, dtype=np.uint64)[0])
        for name, child in zip(names, children, strict=True)
    }


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    """Seed stdlib random, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)
