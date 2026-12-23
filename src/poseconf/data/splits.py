"""Seeded frame lists: val_tune / val_cal / val_test (synthetic) and poolA / poolB (HIL)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from poseconf.results import REPO_ROOT

# Per-domain stream keys for the permutation. Changing one changes the splits.
DOMAIN_KEYS: dict[str, int] = {"synthetic": 0, "lightbox": 1, "sunlamp": 2}
HIL_DOMAINS = ("lightbox", "sunlamp")

# (config key, file suffix), in split order.
_SYNTHETIC_SPLITS = (("val_tune", "val_tune"), ("val_cal", "val_cal"), ("val_test", "val_test"))
_HIL_SPLITS = (("pool_a", "poolA"), ("pool_b", "poolB"))

SPLIT_NAMES: tuple[str, ...] = tuple(f"synthetic_{s}" for _, s in _SYNTHETIC_SPLITS) + tuple(
    f"{d}_{s}" for d in HIL_DOMAINS for _, s in _HIL_SPLITS
)
DEFAULT_SPLIT_DIR = REPO_ROOT / "splits"


def split_sizes(n: int, fractions: Sequence[float]) -> list[int]:
    """Split sizes: round-half-down of `n * f` for all but the last, which takes the remainder."""
    exact = [Fraction(f).limit_denominator(10**6) for f in fractions]
    if n < 0 or not exact or any(f <= 0 for f in exact) or sum(exact) != 1:
        raise ValueError(f"need n >= 0 and positive fractions summing to 1, got {n}, {fractions}")
    sizes = [math.ceil(n * f - Fraction(1, 2)) for f in exact[:-1]]
    sizes.append(n - sum(sizes))
    if sizes[-1] < 0:
        raise ValueError(f"split sizes {sizes} for n={n} are not all non-negative")
    return sizes


def assign_splits(
    names: Sequence[str], fractions: Mapping[str, float], *, seed: int, key: int
) -> dict[str, list[str]]:
    """Assign filenames to splits with a seeded permutation of the sorted names."""
    ordered = sorted(names)
    if len(set(ordered)) != len(ordered):
        raise ValueError("filenames must be unique")
    sizes = split_sizes(len(ordered), list(fractions.values()))
    perm = np.random.default_rng(np.random.SeedSequence([seed, key])).permutation(len(ordered))
    out: dict[str, list[str]] = {}
    start = 0
    for split, size in zip(fractions, sizes, strict=True):
        out[split] = sorted(ordered[i] for i in perm[start : start + size])
        start += size
    return out


def domain_fractions(config: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Per-domain split name -> fraction, from the `splits` block of `configs/conformal.yaml`."""
    synthetic, hil = config["splits"]["synthetic_validation"], config["splits"]["hil"]
    out = {"synthetic": {f"synthetic_{s}": float(synthetic[k]) for k, s in _SYNTHETIC_SPLITS}}
    for domain in HIL_DOMAINS:
        out[domain] = {f"{domain}_{s}": float(hil[k]) for k, s in _HIL_SPLITS}
    return out


def write_splits(splits: Mapping[str, Sequence[str]], out_dir: str | Path) -> None:
    """Write `<out_dir>/<name>.txt`, one sorted filename per line, for each split."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, members in splits.items():
        text = "".join(f"{member}\n" for member in sorted(members))
        (out / f"{name}.txt").write_text(text, encoding="utf-8")


def load_split(name: str, split_dir: str | Path = DEFAULT_SPLIT_DIR) -> list[str]:
    """Filenames of one split."""
    if name not in SPLIT_NAMES:
        raise KeyError(f"unknown split {name!r}; expected one of {SPLIT_NAMES}")
    return (Path(split_dir) / f"{name}.txt").read_text(encoding="utf-8").splitlines()
