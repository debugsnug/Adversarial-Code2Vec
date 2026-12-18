"""
Pretrained CodeBERTa-small-v1 classifier for vulnerability detection
and adversarial robustness comparison against Code2Vec.
"""

from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class CodeBERTaClassifier(nn.Module):
    """
    Frozen or fine-tunable CodeBERTa-small-v1 encoder with LayerNorm + MLP head.
    Supports both raw source-code inference and embedding-space adversarial attacks.
    """

    def __init__(
        self,
        model_name: str = "huggingface/CodeBERTa-small-v1",
        num_classes: int = 2,
        max_length: int = 256,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.max_length = max_length
        self.num_classes = num_classes
        hidden = self.encoder.config.hidden_size

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    @torch.no_grad()
    def encode_sources(self, sources: List[str], batch_size: int = 16) -> torch.Tensor:
        """Compute mean-pooled 768-d embeddings for a list of Python source strings."""
        self.encoder.eval()
        device = next(self.classifier.parameters()).device
        all_embs = []
        for i in range(0, len(sources), batch_size):
            batch_src = sources[i : i + batch_size]
            enc = self.tokenizer(
                batch_src,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(device)
            out = self.encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            all_embs.append(self.norm(pooled).cpu())
        return torch.cat(all_embs, dim=0)

    def forward_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.classifier(embeddings)

    def forward(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.classifier(embeddings), embeddings
