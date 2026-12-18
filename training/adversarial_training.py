"""
Adversarial training methods for Code2Vec:
1. PGDAdversarialTrainer: Embedding-space PGD adversarial training + optional path dropout.
2. TRADESTrainer: TRADES (Zhang et al., ICML 2019) balancing clean CE and KL divergence.
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from attacks.gradient_attacks import PGDAttack
from training.trainer import evaluate_clean


def _evaluate_pgd_accuracy(
    model: nn.Module,
    loader: DataLoader,
    pgd: PGDAttack,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        ctx, mask, labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        adv_emb = pgd.attack(ctx, labels, mask=mask)
        with torch.no_grad():
            logits = model.forward_from_embeddings(adv_emb)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += labels.size(0)
    if was_training:
        model.train()
    return correct / max(total, 1)


class PGDAdversarialTrainer:
    """PGD adversarial training in code-embedding space (with optional path dropout)."""

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.15,
        steps: int = 5,
        alpha: float = 0.04,
        path_dropout_prob: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.pgd = PGDAttack(self.model, epsilon=epsilon, steps=steps, alpha=alpha)
        self.path_dropout_prob = path_dropout_prob
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 15,
    ) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {
            "loss": [],
            "clean_acc": [],
            "robust_acc": [],
        }

        for _ in range(epochs):
            self.model.train()
            total_loss = 0.0
            total = 0

            for batch in train_loader:
                ctx, mask, labels = (
                    batch[0].to(self.device),
                    batch[1].to(self.device),
                    batch[2].to(self.device),
                )
                # Random path dropout during training to harden against path ablation / smoothing
                if self.path_dropout_prob > 0.0:
                    keep = (torch.rand_like(mask) >= self.path_dropout_prob).float()
                    sub_mask = mask * keep
                    empty = (sub_mask.sum(dim=1) == 0) & (mask.sum(dim=1) > 0)
                    if empty.any():
                        sub_mask[empty, 0] = mask[empty, 0]
                else:
                    sub_mask = mask

                adv_emb = self.pgd.attack(ctx, labels, mask=sub_mask)

                self.model.train()
                self.optimizer.zero_grad()
                clean_logits, _ = self.model(ctx, mask=sub_mask)
                adv_logits = self.model.forward_from_embeddings(adv_emb.detach())
                loss = 0.5 * self.criterion(clean_logits, labels) + 0.5 * self.criterion(adv_logits, labels)
                loss.backward()
                self.optimizer.step()

                total_loss += float(loss.item()) * labels.size(0)
                total += labels.size(0)

            history["loss"].append(total_loss / max(total, 1))
            eval_loader = val_loader if val_loader is not None else train_loader
            history["clean_acc"].append(evaluate_clean(self.model, eval_loader, self.device)["accuracy"])
            history["robust_acc"].append(_evaluate_pgd_accuracy(self.model, eval_loader, self.pgd, self.device))

        return history


class TRADESTrainer:
    """
    TRADES adversarial training:
    L = CE(f(x), y) + beta * KL(f(x) || f(x_adv))
    """

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.15,
        steps: int = 5,
        alpha: float = 0.04,
        beta: float = 2.0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.epsilon = epsilon
        self.steps = steps
        self.alpha = alpha
        self.beta = beta
        self.pgd = PGDAttack(self.model, epsilon=epsilon, steps=steps, alpha=alpha)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

    def _trades_inner_max(self, embeddings: torch.Tensor, clean_probs: torch.Tensor) -> torch.Tensor:
        adv_emb = embeddings.detach() + 0.001 * torch.randn_like(embeddings)
        for _ in range(self.steps):
            adv_var = adv_emb.detach().requires_grad_(True)
            adv_logits = self.model.forward_from_embeddings(adv_var)
            kl = F.kl_div(
                F.log_softmax(adv_logits, dim=1),
                clean_probs,
                reduction="batchmean",
            )
            grad = torch.autograd.grad(kl, adv_var, only_inputs=True)[0]
            with torch.no_grad():
                adv_emb = adv_var + self.alpha * torch.sign(grad)
                delta = torch.clamp(adv_emb - embeddings, -self.epsilon, self.epsilon)
                adv_emb = embeddings + delta
        return adv_emb.detach()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 15,
    ) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {"loss": [], "clean_acc": [], "robust_acc": []}

        for _ in range(epochs):
            self.model.train()
            total_loss = 0.0
            total = 0

            for batch in train_loader:
                ctx, mask, labels = (
                    batch[0].to(self.device),
                    batch[1].to(self.device),
                    batch[2].to(self.device),
                )
                with torch.no_grad():
                    clean_logits_eval, emb_eval = self.model(ctx, mask=mask)
                    clean_probs = F.softmax(clean_logits_eval, dim=1)

                adv_emb = self._trades_inner_max(emb_eval, clean_probs)

                self.model.train()
                self.optimizer.zero_grad()
                clean_logits, _ = self.model(ctx, mask=mask)
                adv_logits = self.model.forward_from_embeddings(adv_emb)
                loss_natural = F.cross_entropy(clean_logits, labels)
                loss_robust = F.kl_div(
                    F.log_softmax(adv_logits, dim=1),
                    F.softmax(clean_logits, dim=1),
                    reduction="batchmean",
                )
                loss = loss_natural + self.beta * loss_robust
                loss.backward()
                self.optimizer.step()

                total_loss += float(loss.item()) * labels.size(0)
                total += labels.size(0)

            history["loss"].append(total_loss / max(total, 1))
            eval_loader = val_loader if val_loader is not None else train_loader
            history["clean_acc"].append(evaluate_clean(self.model, eval_loader, self.device)["accuracy"])
            history["robust_acc"].append(_evaluate_pgd_accuracy(self.model, eval_loader, self.pgd, self.device))

        return history
