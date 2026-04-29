import os
import argparse
import pandas as pd
import gdown
from config import (DATA_DIR, RESULTS_DIR,
                    CRAIGSLIST_CSV, EPA_CSV, NHTSA_CSV,
                    NHTSA_MAKES, MERGED_CSV,
                    LR_MODEL_FILE, RF_MODEL_FILE,
                    MODEL_DRIVE_URL, DATA_DRIVE_URL)
from load import load_craigslist, load_epa, fetch_nhtsa_models
from process import clean_and_merge
from analyze import run_eda, train_and_evaluate, evaluate_from_disk


# AI generated: wrap gdown.download with consistent printing; handles
# Google Drive's large-file confirmation flow automatically.
def download_from_drive(url, output_path):
    """Download a file from Google Drive using gdown. Handles big files & confirmation pages."""
    print(f"Downloading from Google Drive to {output_path}...")
    gdown.download(url=url, output=output_path, quiet=False)
    print(f"Download complete: {output_path}")


def run_train():
    """Full training pipeline: load 3 sources, merge, EDA, train+evaluate."""
    print("\n--- Loading data ---")
    craigslist_df = load_craigslist(CRAIGSLIST_CSV)
    epa_df = load_epa(EPA_CSV)
    nhtsa_df = fetch_nhtsa_models(NHTSA_CSV, NHTSA_MAKES)
    print("\n" + "=" * 50 + "\n")

    print("\n--- Cleaning and merging ---")
    df = clean_and_merge(craigslist_df, epa_df, nhtsa_df)
    print(f"\nFinal dataset: {len(df)} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
    print(f"\nSample of 3 rows:")
    print(df.head(3))
    print("\n" + "=" * 50 + "\n")

    print("\n--- Analyzing ---")
    run_eda(df, result_dir=RESULTS_DIR)
    train_and_evaluate(df, result_dir=RESULTS_DIR)


# AI generated: evaluation pipeline with three-tier resolution for the RF
# model and merged dataset (CLI link > local file > config fallback URL).
def run_evaluation(model_link, data_link):
    """Evaluation pipeline: load saved models from disk (optionally from GDrive)."""
    rf_path = f"{RESULTS_DIR}/{RF_MODEL_FILE}"
    lr_path = f"{RESULTS_DIR}/{LR_MODEL_FILE}"

    # Handle RF model: command-line link > local file > config fallback URL
    if model_link:
        download_from_drive(model_link, rf_path)
    elif not os.path.exists(rf_path):
        if MODEL_DRIVE_URL:
            print(f"No local model found, falling back to config MODEL_DRIVE_URL")
            download_from_drive(MODEL_DRIVE_URL, rf_path)
        else:
            raise FileNotFoundError(
                f"No local model found at {rf_path}. "
                f"Please provide --model_link <google_drive_url>."
            )

    # LR model is always loaded from disk (small enough for Git)
    if not os.path.exists(lr_path):
        raise FileNotFoundError(
            f"No local LR model found at {lr_path}. "
            f"This file should be in the repo - please re-clone or run --train first."
        )

    # Handle merged data: command-line link > local file > config fallback URL
    if data_link:
        download_from_drive(data_link, MERGED_CSV)
    elif not os.path.exists(MERGED_CSV):
        if DATA_DRIVE_URL:
            print(f"No local data found, falling back to config DATA_DRIVE_URL")
            download_from_drive(DATA_DRIVE_URL, MERGED_CSV)
        else:
            raise FileNotFoundError(
                f"No merged data found at {MERGED_CSV}. "
                f"Please provide --data_link <google_drive_url>."
            )

    print(f"\n--- Loading merged data from {MERGED_CSV} ---")
    df = pd.read_csv(MERGED_CSV)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    print("\n" + "=" * 50 + "\n")

    evaluate_from_disk(df, result_dir=RESULTS_DIR)


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    parser = argparse.ArgumentParser(description="Used car price analysis pipeline.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true",
                      help="Run full training pipeline from raw data sources.")
    mode.add_argument("--evaluation", action="store_true",
                      help="Load saved models and evaluate.")
    parser.add_argument("--model_link", default=None,
                        help="Google Drive URL for the RF model (evaluation mode).")
    parser.add_argument("--data_link", default=None,
                        help="Google Drive URL for the merged dataset (evaluation mode).")
    args = parser.parse_args()

    if args.train:
        run_train()
        print("\n--- Data collection and analysis complete. Check the 'results' directory. ---")
    else:
        run_evaluation(args.model_link, args.data_link)
        print("\n--- Evaluation complete. Check the 'results' directory. ---")
