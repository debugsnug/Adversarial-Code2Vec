"""
Defense-hardened Code2Vec variants:
1. PathAblationCertifiedCode2Vec: Discrete randomized smoothing over AST path contexts
   with Clopper-Pearson certified bounds against path insertion/deletion.
2. AttentionBoundedCode2Vec: Caps per-context attention concentration to resist
   dead-code / high-salience path injection attacks.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import beta as beta_dist

from models.code2vec_model import RobustCode2Vec


def _clopper_pearson_lower(k: int, n: int, alpha: float = 0.01) -> float:
    """One-sided Clopper-Pearson lower confidence bound for Binomial(n, p)."""
    if k <= 0:
        return 0.0
    if k >= n:
        return 1.0 - alpha
    return float(beta_dist.ppf(alpha, k, n - k + 1))


class PathAblationCertifiedCode2Vec(nn.Module):
    """
    Discrete Randomized Smoothing for Code2Vec AST Path Contexts.
    Randomly keeps each valid AST path context with probability `keep_prob`.
    Provides a provable certified radius `r` (number of perturbed/injected/deleted
    AST paths tolerated without changing the smoothed prediction).
    """

    def __init__(
        self,
        base_model: RobustCode2Vec,
        keep_prob: float = 0.15,
        alpha: float = 0.05,
    ):
        super().__init__()
        self.base_model = base_model
        self.keep_prob = keep_prob
        self.alpha = alpha

    def _certify_radius_bernoulli(self, p_lower: float) -> int:
        """
        Compute maximum integer r (number of changed/inserted paths) such that
        (1 - keep_prob)^r * (1) preserves majority:
        Under independent Bernoulli(q) retention, changing r paths changes the
        retained set only if at least one of those r paths is retained:
        Pr[at least one of r paths retained] = 1 - (1 - q)^r.
        Prediction is provably invariant if p_lower - 0.5 > 1 - (1 - q)^r,
        i.e., (1 - q)^r > 1.5 - p_lower.
        """
        if p_lower <= 0.5:
            return 0
        q = self.keep_prob
        target = 1.5 - p_lower
        if target <= 0:
            return 999
        if target >= 1.0:
            return 0
        # r * log(1 - q) > log(target)  => r < log(target) / log(1 - q)
        r = math.floor(math.log(target) / math.log(1.0 - q) - 1e-9)
        return max(0, r)

    @torch.no_grad()
    def forward(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_samples: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            predicted_class: (batch_size,) smoothed prediction (-1 if abstained)
            confidence: (batch_size,) empirical vote fraction
            certified_radii: (batch_size,) certified number of AST path edits
        """
        was_training = self.base_model.training
        self.base_model.eval()

        if mask is None:
            mask = (path_contexts[:, :, 0] != 0).float()

        batch_size, num_ctx, _ = path_contexts.shape
        num_classes = self.base_model.num_classes
        vote_counts = torch.zeros((batch_size, num_classes), device=path_contexts.device)

        for _ in range(num_samples):
            bern = (torch.rand((batch_size, num_ctx), device=path_contexts.device) < self.keep_prob).float()
            sub_mask = mask * bern
            # Ensure at least one context remains if original mask had any
            empty_rows = (sub_mask.sum(dim=1) == 0) & (mask.sum(dim=1) > 0)
            if empty_rows.any():
                sub_mask[empty_rows, 0] = mask[empty_rows, 0]

            logits, _ = self.base_model(path_contexts, mask=sub_mask)
            preds = logits.argmax(dim=1)
            vote_counts += F.one_hot(preds, num_classes=num_classes).float()

        if was_training:
            self.base_model.train()

        top_votes, predicted_class = vote_counts.max(dim=1)
        confidence = top_votes / float(num_samples)

        radii = []
        for i in range(batch_size):
            k = int(top_votes[i].item())
            p_low = _clopper_pearson_lower(k, num_samples, alpha=self.alpha)
            r = self._certify_radius_bernoulli(p_low)
            if p_low <= 0.5:
                predicted_class[i] = -1
            radii.append(r)

        certified_radii = torch.tensor(radii, dtype=torch.long, device=path_contexts.device)
        return predicted_class, confidence, certified_radii


class AttentionBoundedCode2Vec(nn.Module):
    """
    Hardens Code2Vec against dead-code / single-path injection by clamping
    maximum per-context attention weight and renormalizing.
    """

    def __init__(self, base_model: RobustCode2Vec, max_attn_weight: float = 0.12):
        super().__init__()
        self.base_model = base_model
        self.max_attn_weight = max_attn_weight
        self.num_classes = base_model.num_classes

    def get_embeddings(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = (path_contexts[:, :, 0] != 0).float()

        combined = self.base_model.encoder.embed_contexts(path_contexts)
        attn_logits = torch.matmul(combined, self.base_model.encoder.attention_weights).squeeze(-1)
        attn_logits = attn_logits.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(attn_logits, dim=1) * mask

        # Clamp attention weights so no single injected path dominates
        attn = torch.clamp(attn, max=self.max_attn_weight)
        denom = attn.sum(dim=1, keepdim=True).clamp(min=1e-8)
        attn = attn / denom

        code_vector = torch.bmm(attn.unsqueeze(1), combined).squeeze(1)
        return self.base_model.robust_norm(code_vector)

    def forward_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.base_model.classifier(embeddings)

    def forward(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.get_embeddings(path_contexts, mask=mask)
        logits = self.forward_from_embeddings(embeddings)
        return logits, embeddings
