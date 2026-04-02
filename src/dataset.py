from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import CLASS_NAMES, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD

LABEL_TO_INDEX = {label: index for index, label in enumerate(CLASS_NAMES)}


def encode_label(label_string: str) -> int:
    cleaned_label = str(label_string).strip().upper()
    if cleaned_label not in LABEL_TO_INDEX:
        raise ValueError(f"Unknown class label: {label_string}")
    return LABEL_TO_INDEX[cleaned_label]


def build_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


def build_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


class PneumoniaDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        transform: Callable | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {self.csv_path}")

        self.data = pd.read_csv(self.csv_path)
        required_columns = {"image_path", "label"}
        missing = required_columns - set(self.data.columns)
        if missing:
            raise ValueError(
                f"{self.csv_path} is missing columns {sorted(missing)}. "
                "Use scripts/prepare_pneumonia_csv.py to build the correct split files."
            )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.data.iloc[index]
        image_path = Path(row["image_path"]).expanduser().resolve()
        image = Image.open(image_path).convert("RGB")
        label = torch.tensor(encode_label(row["label"]), dtype=torch.long)

        if self.transform is not None:
            image = self.transform(image)

        return image, label, str(image_path)


def create_dataloader(
    csv_path: str | Path,
    transform: Callable,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = False,
) -> DataLoader:
    dataset = PneumoniaDataset(
        csv_path=csv_path,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )
