from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy a few sample X-rays into sample_images/ for demo use.")
    parser.add_argument("--test-csv", required=True, help="Path to test split CSV.")
    parser.add_argument("--output-dir", default="sample_images", help="Where to copy the demo images.")
    parser.add_argument("--count", type=int, default=3, help="How many images to copy.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_frame = pd.read_csv(args.test_csv).head(args.count)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied_rows: list[dict[str, str]] = []
    for _, row in test_frame.iterrows():
        source = Path(row["image_path"]).expanduser().resolve()
        destination = output_dir / source.name
        shutil.copy2(source, destination)
        copied_rows.append({"filename": source.name, "label": row["label"]})

    pd.DataFrame(copied_rows).to_csv(output_dir / "sample_labels.csv", index=False)
    print(f"Copied {len(copied_rows)} images to {output_dir}")


if __name__ == "__main__":
    main()
