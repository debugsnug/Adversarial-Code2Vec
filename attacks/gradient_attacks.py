"""
Gradient-based adversarial attacks on Code2Vec classifiers.
FGSM, PGD, C&W, and Universal Adversarial Perturbation operating
in the learned code-embedding space.
"""

from typing import Optional
import torch
import torch.nn as nn


class FGSMAttack:
    """Fast Gradient Sign Method attack in code-embedding space."""

    def __init__(self, model: nn.Module, epsilon: float = 0.1):
        self.model = model
        self.epsilon = epsilon

    def attack(
        self,
        path_contexts: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate adversarial embeddings via FGSM."""
        was_training = self.model.training
        self.model.eval()

        with torch.no_grad():
            base_embeddings = self.model.get_embeddings(path_contexts, mask=mask)

        adv_input = base_embeddings.clone().detach().requires_grad_(True)
        logits = self.model.forward_from_embeddings(adv_input)
        loss = nn.CrossEntropyLoss()(logits, labels)

        grad = torch.autograd.grad(loss, adv_input, only_inputs=True)[0]
        with torch.no_grad():
            adversarial_embeddings = base_embeddings + self.epsilon * torch.sign(grad)

        if was_training:
            self.model.train()
        return adversarial_embeddings


class PGDAttack:
    """Projected Gradient Descent (L_inf) attack in code-embedding space."""

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.1,
        steps: int = 10,
        alpha: float = 0.02,
        random_start: bool = True,
    ):
        self.model = model
        self.epsilon = epsilon
        self.steps = steps
        self.alpha = alpha
        self.random_start = random_start

    def attack(
        self,
        path_contexts: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate adversarial embeddings via PGD."""
        was_training = self.model.training
        self.model.eval()

        with torch.no_grad():
            embeddings = self.model.get_embeddings(path_contexts, mask=mask)

        if self.random_start:
            adv_embeddings = embeddings + torch.empty_like(embeddings).uniform_(
                -self.epsilon, self.epsilon
            )
        else:
            adv_embeddings = embeddings.clone()

        for _ in range(self.steps):
            adv_var = adv_embeddings.detach().requires_grad_(True)
            logits = self.model.forward_from_embeddings(adv_var)
            loss = nn.CrossEntropyLoss()(logits, labels)
            grad = torch.autograd.grad(loss, adv_var, only_inputs=True)[0]

            with torch.no_grad():
                adv_embeddings = adv_var + self.alpha * torch.sign(grad)
                delta = torch.clamp(adv_embeddings - embeddings, -self.epsilon, self.epsilon)
                adv_embeddings = embeddings + delta

        if was_training:
            self.model.train()
        return adv_embeddings


class CWAttack:
    """Carlini & Wagner L2 attack in code-embedding space."""

    def __init__(
        self,
        model: nn.Module,
        c: float = 1.0,
        steps: int = 50,
        learning_rate: float = 0.02,
    ):
        self.model = model
        self.c = c
        self.steps = steps
        self.lr = learning_rate

    def attack(
        self,
        path_contexts: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate adversarial embeddings via C&W optimization."""
        was_training = self.model.training
        self.model.eval()

        with torch.no_grad():
            embeddings = self.model.get_embeddings(path_contexts, mask=mask)

        delta = torch.zeros_like(embeddings, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=self.lr)
        ce = nn.CrossEntropyLoss()

        for _ in range(self.steps):
            adv_embeddings = embeddings + delta
            logits = self.model.forward_from_embeddings(adv_embeddings)
            # Maximize cross-entropy on true label while minimizing L2 perturbation
            loss_misclass = -ce(logits, labels)
            loss_perturb = torch.mean(torch.norm(delta, p=2, dim=1))
            loss = loss_perturb + self.c * loss_misclass

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if was_training:
            self.model.train()

        with torch.no_grad():
            return embeddings + delta


class UniversalAdversarialPerturbation:
    """Compute a single universal perturbation across a dataset in embedding space."""

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.2,
        step_size: float = 0.02,
        steps: int = 10,
    ):
        self.model = model
        self.epsilon = epsilon
        self.step_size = step_size
        self.steps = steps

    def compute_uap(self, data_loader) -> torch.Tensor:
        """Compute universal perturbation vector of shape (embedding_dim,)."""
        was_training = self.model.training
        self.model.eval()

        device = next(self.model.parameters()).device
        emb_dim = self.model.encoder.embedding_dim if hasattr(self.model, "encoder") else self.model.base_model.encoder.embedding_dim
        perturbation = torch.zeros(emb_dim, device=device)

        for _ in range(self.steps):
            for batch in data_loader:
                path_contexts, mask, labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                with torch.no_grad():
                    embeddings = self.model.get_embeddings(path_contexts, mask=mask)

                pert_var = perturbation.detach().requires_grad_(True)
                perturbed = embeddings + pert_var.unsqueeze(0)
                logits = self.model.forward_from_embeddings(perturbed)
                loss = nn.CrossEntropyLoss()(logits, labels)

                grad = torch.autograd.grad(loss, pert_var, only_inputs=True)[0]
                with torch.no_grad():
                    perturbation = perturbation + self.step_size * torch.sign(grad)
                    perturbation = torch.clamp(perturbation, -self.epsilon, self.epsilon)

        if was_training:
            self.model.train()
        return perturbation
