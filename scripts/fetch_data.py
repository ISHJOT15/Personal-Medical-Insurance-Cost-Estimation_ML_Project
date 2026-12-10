"""Download MEPS HC-251 and build the curated adult modeling dataset."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_prep import prepare_curated_dataset


def main() -> None:
    df, audit = prepare_curated_dataset()
    print(f"Saved curated dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
