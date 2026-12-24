"""
MindWipe - Dataset Preparation Utility
Downloads and caches TOFU, MUSE, and RWKU datasets locally into data/
for offline execution on Google Colab T4 or remote machines.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset
from mindwipe.data import (
    DEFAULT_MUSE_DIR,
    DEFAULT_RWKU_DIR,
    DEFAULT_TOFU_DIR,
    RWKU_DATASET_NAME,
    TOFU_DATASET_NAME,
)


def prepare_tofu(splits: list[str]) -> None:
    for cfg in splits:
        target = os.path.join(DEFAULT_TOFU_DIR, cfg)
        if os.path.exists(target):
            print(f"[TOFU] Already exists locally: {target}")
            continue
        print(f"[TOFU] Downloading '{cfg}' from {TOFU_DATASET_NAME}...")
        ds = load_dataset(TOFU_DATASET_NAME, cfg)
        os.makedirs(target, exist_ok=True)
        ds.save_to_disk(target)
        print(f"[TOFU] Saved '{cfg}' -> {target}")


def prepare_muse(domains: list[str]) -> None:
    repo_map = {
        "muse-news": "MUSE-Bench/MUSE-News",
        "muse-books": "MUSE-Bench/MUSE-Books",
    }
    for domain in domains:
        target = os.path.join(DEFAULT_MUSE_DIR, domain)
        if os.path.exists(target):
            print(f"[MUSE] Already exists locally: {target}")
            continue
        repo = repo_map[domain]
        print(f"[MUSE] Downloading '{domain}' from {repo}...")
        ds = load_dataset(repo)
        os.makedirs(target, exist_ok=True)
        ds.save_to_disk(target)
        print(f"[MUSE] Saved '{domain}' -> {target}")


def prepare_rwku(configs: list[str]) -> None:
    for cfg in configs:
        target = os.path.join(DEFAULT_RWKU_DIR, cfg)
        if os.path.exists(target):
            print(f"[RWKU] Already exists locally: {target}")
            continue
        print(f"[RWKU] Downloading '{cfg}' from {RWKU_DATASET_NAME}...")
        ds = load_dataset(RWKU_DATASET_NAME, cfg)
        os.makedirs(target, exist_ok=True)
        ds.save_to_disk(target)
        print(f"[RWKU] Saved '{cfg}' -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TOFU, MUSE, and RWKU datasets locally")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["tofu", "muse", "rwku"],
        choices=["tofu", "muse", "rwku"],
        help="Datasets to download/verify locally",
    )
    args = parser.parse_args()

    if "tofu" in args.datasets:
        prepare_tofu(["full", "forget01", "forget05", "forget10", "retain90", "retain95", "retain99"])
    if "muse" in args.datasets:
        prepare_muse(["muse-news", "muse-books"])
    if "rwku" in args.datasets:
        prepare_rwku(["forget_level1", "forget_level2", "neighbor_level1", "neighbor_level2", "mia_forget", "mia_retain"])

    print("\nDataset preparation complete!")


if __name__ == "__main__":
    main()
