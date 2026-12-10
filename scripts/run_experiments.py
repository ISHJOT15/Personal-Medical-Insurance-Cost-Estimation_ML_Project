"""Master CLI entrypoint to run EDA, leak-free model tuning, clustering, and evaluation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_prep import load_curated_dataset
from src.eda import generate_eda_figures
from src.modeling import run_all_experiments


def main() -> None:
    df = load_curated_dataset()
    print(f"Loaded curated cohort: {df.shape[0]} rows x {df.shape[1]} columns")
    generate_eda_figures(df)
    print("EDA figures updated.")
    meta = run_all_experiments()
    print("Experiments finished cleanly:")
    print(
        json.dumps(
            {
                k: meta[k]
                for k in [
                    "n_train",
                    "n_test",
                    "n_raw_features",
                    "n_encoded_features",
                    "n_models",
                    "best_log_model",
                    "best_raw_model",
                    "lasso_nonzero_features",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
