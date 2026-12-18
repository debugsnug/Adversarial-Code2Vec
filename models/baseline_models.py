"""
Sequence-based baseline model for Code2Vec comparison:
BiGRUPathClassifier processes embedded AST path contexts with a
Bidirectional GRU + masked mean pooling instead of bag-of-paths attention.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn

from models.code2vec_model import Code2VecClassifier


class BiGRUPathClassifier(nn.Module):
    """Bidirectional GRU baseline over AST path-context embeddings."""

    def __init__(
        self,
        vocab_size: int = 10000,
        path_vocab_size: Optional[int] = None,
        embedding_dim: int = 64,
        max_contexts: int = 160,
        num_classes: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.path_vocab_size = path_vocab_size or vocab_size
        self.embedding_dim = embedding_dim
        self.max_contexts = max_contexts
        self.num_classes = num_classes

        self.token_embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=0)
        self.path_embedding = nn.Embedding(self.path_vocab_size, embedding_dim, padding_idx=0)
        self.context_proj = nn.Linear(embedding_dim * 3, embedding_dim, bias=False)

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=embedding_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.classifier = Code2VecClassifier(embedding_dim=embedding_dim, num_classes=num_classes)

    def get_embeddings(
        self,
        path_contexts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = (path_contexts[:, :, 0] != 0).float()

        s = self.token_embedding(path_contexts[:, :, 0])
        p = self.path_embedding(path_contexts[:, :, 1])
        e = self.token_embedding(path_contexts[:, :, 2])
        ctx_vec = torch.tanh(self.context_proj(torch.cat([s, p, e], dim=-1)))

        gru_out, _ = self.gru(ctx_vec)
        masked = gru_out * mask.unsqueeze(-1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = masked.sum(dim=1) / denom
        return self.norm(pooled)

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
