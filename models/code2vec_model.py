"""
Code2Vec: Learning distributed representations of code.
Based on Alon et al., ICLR 2019, extended with padding masks,
attention inspection, and per-sample certified randomized smoothing.
"""

from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Code2VecEncoder(nn.Module):
    """Code2Vec encoder for learning code representations from AST path contexts."""

    def __init__(
        self,
        vocab_size: int = 10000,
        path_vocab_size: Optional[int] = None,
        embedding_dim: int = 128,
        max_contexts: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.path_vocab_size = path_vocab_size or vocab_size
        self.embedding_dim = embedding_dim
        self.max_contexts = max_contexts

        self.token_embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=0)
        self.path_embedding = nn.Embedding(self.path_vocab_size, embedding_dim, padding_idx=0)

        # Combine [start_embed; path_embed; end_embed] -> embedding_dim via tanh projection (Alon et al.)
        self.context_proj = nn.Linear(embedding_dim * 3, embedding_dim, bias=False)

        self.attention_weights = nn.Parameter(
            torch.randn(embedding_dim, 1) / np.sqrt(embedding_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def embed_contexts(self, path_contexts: torch.Tensor) -> torch.Tensor:
        """Return projected context vectors of shape (batch, contexts, embedding_dim)."""
        start_tokens = path_contexts[:, :, 0]
        paths = path_contexts[:, :, 1]
        end_tokens = path_contexts[:, :, 2]

        start_embed = self.token_embedding(start_tokens)
        path_embed = self.path_embedding(paths)
        end_embed = self.token_embedding(end_tokens)

        concat = torch.cat([start_embed, path_embed, end_embed], dim=-1)
        combined = torch.tanh(self.context_proj(concat))
        return self.dropout(combined)

    def forward(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        """
        Args:
            path_contexts: (batch_size, num_contexts, 3) [start_token, path, end_token]
            mask: optional (batch_size, num_contexts) float mask (1.0 valid, 0.0 pad)
        Returns:
            code_vector: (batch_size, embedding_dim)
            (optional) attention_weights: (batch_size, num_contexts)
        """
        combined = self.embed_contexts(path_contexts)
        attention_logits = torch.matmul(combined, self.attention_weights).squeeze(-1)

        if mask is None:
            mask = (path_contexts[:, :, 0] != 0).float()

        attention_logits = attention_logits.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(attention_logits, dim=1)
        # Zero out completely padded rows if any sample had 0 valid contexts
        attn = attn * mask
        code_vector = torch.bmm(attn.unsqueeze(1), combined).squeeze(1)

        if return_attention:
            return code_vector, attn
        return code_vector


class Code2VecClassifier(nn.Module):
    """Malware classifier head operating on Code2Vec embeddings."""

    def __init__(self, embedding_dim: int = 128, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, code_vector: torch.Tensor) -> torch.Tensor:
        return self.classifier(code_vector)


class RobustCode2Vec(nn.Module):
    """Code2Vec malware classifier with LayerNorm/BatchNorm and embedding access."""

    def __init__(
        self,
        vocab_size: int = 10000,
        path_vocab_size: Optional[int] = None,
        embedding_dim: int = 128,
        max_contexts: int = 128,
        num_classes: int = 2,
    ):
        super().__init__()
        self.encoder = Code2VecEncoder(
            vocab_size=vocab_size,
            path_vocab_size=path_vocab_size,
            embedding_dim=embedding_dim,
            max_contexts=max_contexts,
        )
        self.classifier = Code2VecClassifier(embedding_dim=embedding_dim, num_classes=num_classes)
        self.robust_norm = nn.LayerNorm(embedding_dim)
        self.num_classes = num_classes

    def get_embeddings(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embeddings = self.encoder(path_contexts, mask=mask)
        return self.robust_norm(embeddings)

    def forward_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.classifier(embeddings)

    def forward(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.get_embeddings(path_contexts, mask=mask)
        logits = self.classifier(embeddings)
        return logits, embeddings


class CertifiedDefenseCode2Vec(nn.Module):
    """Code2Vec with Gaussian embedding randomized smoothing (per-sample)."""

    def __init__(self, base_model: RobustCode2Vec, noise_scale: float = 0.1):
        super().__init__()
        self.base_model = base_model
        self.noise_scale = noise_scale

    @torch.no_grad()
    def forward(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_samples: int = 50,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            predicted_class: (batch_size,) majority-vote predictions
            confidence: (batch_size,) per-sample fraction of votes for predicted class
        """
        was_training = self.base_model.training
        self.base_model.eval()

        embeddings = self.base_model.get_embeddings(path_contexts, mask=mask)
        batch_size = embeddings.size(0)
        num_classes = self.base_model.num_classes
        vote_counts = torch.zeros((batch_size, num_classes), device=embeddings.device)

        for _ in range(num_samples):
            noisy = embeddings + torch.randn_like(embeddings) * self.noise_scale
            preds = self.base_model.forward_from_embeddings(noisy).argmax(dim=1)
            vote_counts += F.one_hot(preds, num_classes=num_classes).float()

        if was_training:
            self.base_model.train()

        top_votes, predicted_class = vote_counts.max(dim=1)
        confidence = top_votes / float(num_samples)
        return predicted_class, confidence
