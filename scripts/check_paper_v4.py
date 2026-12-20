"""Compare the full reproduced CSV set with the included v4 reference."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", type=Path, default=Path("results/reproduction_v4"))
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "results" / "paper_v4"
    expected = sorted(reference.glob("*.csv"))
    if not expected or reference == args.actual.resolve():
        parser.error("Use a separate reproduction directory and keep the reference CSVs intact.")
    for file in expected:
        pd.testing.assert_frame_equal(
            pd.read_csv(file), pd.read_csv(args.actual / file.name),
            check_exact=False, atol=1e-10, rtol=1e-9, obj=file.name)
    print(f"Matched all {len(expected)} reference CSV files.")


if __name__ == "__main__":
    main()
