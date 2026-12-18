"""
Standard trainer for Code2Vec malware classification.
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def evaluate_clean(
    model: nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate clean accuracy and cross-entropy loss on a DataLoader."""
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    ce = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            ctx, mask, labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            logits, _ = model(ctx, mask=mask)
            loss = ce(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)

    if was_training:
        model.train()
    return {
        "accuracy": correct / max(total, 1),
        "loss": total_loss / max(total, 1),
    }


class StandardTrainer:
    """Standard supervised training loop for RobustCode2Vec."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 15,
    ) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_acc": []}

        for _ in range(epochs):
            self.model.train()
            total_loss = 0.0
            correct = 0
            total = 0

            for batch in train_loader:
                ctx, mask, labels = (
                    batch[0].to(self.device),
                    batch[1].to(self.device),
                    batch[2].to(self.device),
                )
                self.optimizer.zero_grad()
                logits, _ = self.model(ctx, mask=mask)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()

                total_loss += float(loss.item()) * labels.size(0)
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                total += labels.size(0)

            history["train_loss"].append(total_loss / max(total, 1))
            history["train_acc"].append(correct / max(total, 1))
            if val_loader is not None:
                val_metrics = evaluate_clean(self.model, val_loader, self.device)
                history["val_acc"].append(val_metrics["accuracy"])

        return history
