from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/val/test CSV files from the extracted pneumonia dataset.")
    parser.add_argument(
        "--dataset-dir",
        default="archive/Pneumonia_Dataset",
        help="Folder containing train/, val/, and test/ subfolders.",
    )
    parser.add_argument("--output-dir", default="data/splits", help="Where to save split CSVs.")
    return parser.parse_args()


def normalize_label(folder_name: str) -> str:
    if folder_name.upper() == "NORMAL":
        return "NORMAL"
    return "PNEUMONIA"


def build_split_rows(split_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for class_dir in sorted([path for path in split_dir.iterdir() if path.is_dir()]):
        label = normalize_label(class_dir.name)
        for image_path in sorted(class_dir.glob("*")):
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            rows.append(
                {
                    "image_path": str(image_path.resolve()),
                    "label": label,
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "val", "test"]:
        split_dir = dataset_dir / split_name
        if not split_dir.exists():
            raise FileNotFoundError(f"Expected split folder not found: {split_dir}")

        split_rows = build_split_rows(split_dir)
        split_frame = pd.DataFrame(split_rows)
        split_frame.to_csv(output_dir / f"{split_name}.csv", index=False)
        print(f"Saved {split_name}.csv with {len(split_frame)} rows")


if __name__ == "__main__":
    main()
