"""Download datasets for a selected research role; run from the repository root."""
import argparse
from pathlib import Path

if __package__:
    from .dataset_setup import DEFAULT_ROOT, run_setup
else:
    from dataset_setup import DEFAULT_ROOT, run_setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cifar10", "svhn", "cifar10c", "all"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT, help="Local data directory (default: repo/data)")
    parser.add_argument("--archive", type=Path, help="Existing official CIFAR-10-C.tar (optional)")
    parser.add_argument("--keep-archive", action="store_true", help="Keep newly downloaded CIFAR-10-C.tar")
    args = parser.parse_args()
    if (args.archive or args.keep_archive) and args.dataset not in ("cifar10c", "all"):
        parser.error("--archive and --keep-archive require cifar10c or all")
    try:
        run_setup(args.dataset, args.data_root.expanduser().resolve(), download=True,
                  archive=args.archive.expanduser().resolve() if args.archive else None,
                  keep_archive=args.keep_archive)
    except Exception as exc:
        parser.exit(1, f"Dataset setup failed: {exc}\nSee docs/data_setup.md for recovery steps.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
