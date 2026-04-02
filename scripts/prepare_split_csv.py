from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/val/test CSVs for ChestX-ray14.")
    parser.add_argument("--metadata-csv", required=True, help="Path to NIH metadata CSV.")
    parser.add_argument("--images-dir", required=True, help="Root directory containing all PNG images.")
    parser.add_argument("--output-dir", default="data/splits", help="Where to save split CSVs.")
    parser.add_argument("--split-csv", default=None, help="Optional CSV with columns Image Index and split.")
    parser.add_argument("--train-list", default=None, help="Optional train_val_list.txt from NIH/Kaggle.")
    parser.add_argument("--test-list", default=None, help="Optional test_list.txt from NIH/Kaggle.")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Validation split from train list.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for validation split.")
    return parser.parse_args()


def build_image_lookup(images_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for image_path in images_dir.rglob("*.png"):
        mapping[image_path.name] = str(image_path.relative_to(images_dir))
    return mapping


def main() -> None:
    args = parse_args()

    metadata = pd.read_csv(args.metadata_csv)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_lookup = build_image_lookup(images_dir)
    if "Image Index" not in metadata.columns or "Finding Labels" not in metadata.columns:
        raise ValueError("Metadata CSV must contain 'Image Index' and 'Finding Labels' columns.")

    metadata = metadata[["Image Index", "Finding Labels"]].rename(
        columns={"Image Index": "image_name", "Finding Labels": "labels"}
    )
    metadata["image_path"] = metadata["image_name"].map(image_lookup)
    metadata = metadata.dropna(subset=["image_path"]).copy()

    if args.split_csv:
        split_frame = pd.read_csv(args.split_csv)
        split_frame = split_frame.rename(columns={"Image Index": "image_name"})
        if "split" not in split_frame.columns:
            raise ValueError("The provided split CSV must contain a 'split' column.")
        merged = metadata.merge(split_frame[["image_name", "split"]], on="image_name", how="inner")
        for split_name in ["train", "val", "test"]:
            split_rows = merged[merged["split"].str.lower() == split_name][["image_path", "labels"]]
            split_rows.to_csv(output_dir / f"{split_name}.csv", index=False)
        print(f"Saved split CSVs to {output_dir}")
        return

    if not args.train_list or not args.test_list:
        raise ValueError(
            "Either provide --split-csv or both --train-list and --test-list."
        )

    train_names = {
        line.strip()
        for line in Path(args.train_list).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    test_names = {
        line.strip()
        for line in Path(args.test_list).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    train_val = metadata[metadata["image_name"].isin(train_names)].sample(frac=1.0, random_state=args.seed)
    test = metadata[metadata["image_name"].isin(test_names)]

    val_count = max(int(len(train_val) * args.val_fraction), 1)
    val = train_val.iloc[:val_count]
    train = train_val.iloc[val_count:]

    train[["image_path", "labels"]].to_csv(output_dir / "train.csv", index=False)
    val[["image_path", "labels"]].to_csv(output_dir / "val.csv", index=False)
    test[["image_path", "labels"]].to_csv(output_dir / "test.csv", index=False)
    print(f"Saved train.csv, val.csv, and test.csv to {output_dir}")


if __name__ == "__main__":
    main()
