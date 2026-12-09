"""Verify local datasets without downloading or changing any files."""
import argparse
from pathlib import Path

if __package__:
    from .dataset_setup import DEFAULT_ROOT, run_setup
else:
    from dataset_setup import DEFAULT_ROOT, run_setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cifar10", "svhn", "cifar10c", "all"), default="all")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT, help="Local data directory (default: repo/data)")
    args = parser.parse_args()
    try:
        run_setup(args.dataset, args.data_root.expanduser().resolve(), download=False)
    except Exception as exc:
        parser.exit(1, f"Dataset verification failed: {exc}\nSee docs/data_setup.md for recovery steps.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
