from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from tqdm import tqdm

from src.config import CLASS_NAMES
from src.dataset import build_eval_transform, build_train_transform, create_dataloader
from src.model import build_model, build_training_components


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a pneumonia classifier with ResNet-50.")
    parser.add_argument("--train-csv", default="data/splits/train.csv", help="Path to train split CSV.")
    parser.add_argument("--val-csv", default="data/splits/val.csv", help="Path to validation split CSV.")
    parser.add_argument("--test-csv", default="data/splits/test.csv", help="Path to test split CSV.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers.")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory to save checkpoints.")
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    with torch.set_grad_enabled(is_train):
        progress = tqdm(loader, leave=False)
        for images, targets, _ in progress:
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            predictions = torch.argmax(logits, dim=1).detach().cpu().numpy()

            all_probs.append(probabilities)
            all_preds.append(predictions)
            all_targets.append(targets.detach().cpu().numpy())
            running_loss += loss.item() * images.size(0)

            progress.set_description(("train" if is_train else "valid") + f" loss={loss.item():.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    auc = float(roc_auc_score(y_true, y_prob))
    accuracy = float(accuracy_score(y_true, y_pred))
    return epoch_loss, auc, accuracy


def evaluate_test_set(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> tuple[float, float, float, list[list[int]]]:
    model.eval()

    running_loss = 0.0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    with torch.no_grad():
        progress = tqdm(loader, leave=False)
        for images, targets, _ in progress:
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            predictions = torch.argmax(logits, dim=1).detach().cpu().numpy()

            all_probs.append(probabilities)
            all_preds.append(predictions)
            all_targets.append(targets.detach().cpu().numpy())
            running_loss += loss.item() * images.size(0)

    test_loss = running_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    auc = float(roc_auc_score(y_true, y_prob))
    accuracy = float(accuracy_score(y_true, y_pred))
    matrix = confusion_matrix(y_true, y_pred).tolist()
    return test_loss, auc, accuracy, matrix


def save_checkpoint(
    model: torch.nn.Module,
    epoch: int,
    val_auc: float,
    checkpoint_path: Path,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "val_auc": val_auc,
        "classes": CLASS_NAMES,
    }
    torch.save(checkpoint, checkpoint_path)


def main() -> None:
    args = parse_args()

    checkpoint_dir = PROJECT_ROOT / args.checkpoint_dir
    reports_dir = PROJECT_ROOT / "reports"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Training on device: {device}")

    train_loader = create_dataloader(
        csv_path=PROJECT_ROOT / args.train_csv,
        transform=build_train_transform(),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
    )
    val_loader = create_dataloader(
        csv_path=PROJECT_ROOT / args.val_csv,
        transform=build_eval_transform(),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )
    test_loader = create_dataloader(
        csv_path=PROJECT_ROOT / args.test_csv,
        transform=build_eval_transform(),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    model = build_model(pretrained=True).to(device)
    criterion, optimizer, scheduler = build_training_components(model)

    best_val_auc = -1.0
    best_checkpoint_path = checkpoint_dir / "best_resnet50_pneumonia.pth"
    history_rows: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_auc, train_accuracy = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_auc, val_accuracy = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(val_auc)

        print(
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"train_auc={train_auc:.4f} | "
            f"val_auc={val_auc:.4f} | "
            f"val_accuracy={val_accuracy:.4f}"
        )

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_auc": train_auc,
                "val_auc": val_auc,
                "train_accuracy": train_accuracy,
                "val_accuracy": val_accuracy,
            }
        )

        epoch_checkpoint_path = checkpoint_dir / f"epoch_{epoch:02d}.pth"
        save_checkpoint(model, epoch, val_auc, epoch_checkpoint_path)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            save_checkpoint(model, epoch, val_auc, best_checkpoint_path)
            print(f"Saved new best checkpoint to {best_checkpoint_path}")

    pd.DataFrame(history_rows).to_csv(reports_dir / "training_history.csv", index=False)

    print("\nLoading best checkpoint for final test evaluation...")
    best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    test_loss, test_auc, test_accuracy, matrix = evaluate_test_set(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test AUC: {test_auc:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("Confusion Matrix:")
    print(matrix)

    with open(reports_dir / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "test_loss": test_loss,
                "test_auc": test_auc,
                "test_accuracy": test_accuracy,
                "confusion_matrix": matrix,
                "classes": CLASS_NAMES,
            },
            file,
            indent=2,
        )

    print(f"\nBest checkpoint: {best_checkpoint_path}")
    print(f"Reports saved in: {reports_dir}")


if __name__ == "__main__":
    main()
