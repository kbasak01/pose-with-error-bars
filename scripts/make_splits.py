"""Write the seeded split lists to `splits/`."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from poseconf.baseline import list_image_filenames, load_synthetic_labels, local_paths
from poseconf.data.splits import (
    DEFAULT_SPLIT_DIR,
    DOMAIN_KEYS,
    HIL_DOMAINS,
    assign_splits,
    domain_fractions,
    write_splits,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = local_paths(args.paths)
    validation = load_synthetic_labels("validation", paths=paths).filenames
    names = {"synthetic": [str(name) for name in validation]}
    for domain in HIL_DOMAINS:
        names[domain] = list_image_filenames(domain, paths=paths)
    seed = int(config["splits"]["seed"])
    for domain, fractions in domain_fractions(config).items():
        splits = assign_splits(names[domain], fractions, seed=seed, key=DOMAIN_KEYS[domain])
        write_splits(splits, args.out_dir)
        for name, members in splits.items():
            print(f"{name:<22} {len(members):>6}")


if __name__ == "__main__":
    main()
