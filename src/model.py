from __future__ import annotations

import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.models import ResNet50_Weights, resnet50

from src.config import CLASS_NAMES


def build_model(pretrained: bool = True) -> nn.Module:
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Linear(2048, len(CLASS_NAMES))
    return model


def build_training_components(model: nn.Module) -> tuple[nn.Module, Adam, ReduceLROnPlateau]:
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    return criterion, optimizer, scheduler
