"""
Robustness evaluation metrics for Code2Vec malware classifiers:
- Clean classification metrics (Accuracy, F1, ROC-AUC)
- Gradient Attack Success Rate (ASR) & Robust Accuracy
- Problem-Space Semantic Attack ASR, AST Edit Distance, Syntax Validity Rate
- Certified Accuracy across discrete AST path-edit radii
- Cross-model Transferability Rate
"""

import ast
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from data.ast_extractor import Code2VecVocabulary
from data.dataset import CodeMalwareDataset
from models.defense_models import PathAblationCertifiedCode2Vec


@torch.no_grad()
def compute_clean_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []

    for batch in loader:
        ctx, mask, labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        logits, _ = model(ctx, mask=mask)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        y_prob.extend(probs[:, 1].cpu().tolist())

    if was_training:
        model.train()

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(set(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = 0.0
    return metrics


def compute_gradient_attack_asr(
    model: nn.Module,
    loader: DataLoader,
    attack,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Evaluate gradient attack on a DataLoader.
    ASR is computed strictly over samples that the model initially classified correctly.
    """
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()

    total = 0
    clean_correct = 0
    robust_correct = 0
    l2_norms: List[float] = []

    for batch in loader:
        ctx, mask, labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        with torch.no_grad():
            clean_logits, clean_emb = model(ctx, mask=mask)
            clean_preds = clean_logits.argmax(dim=1)
            is_clean_correct = clean_preds == labels

        adv_emb = attack.attack(ctx, labels, mask=mask)
        with torch.no_grad():
            adv_logits = model.forward_from_embeddings(adv_emb)
            adv_preds = adv_logits.argmax(dim=1)
            is_adv_correct = adv_preds == labels

            delta = adv_emb - clean_emb
            l2 = torch.norm(delta, p=2, dim=1)
            l2_norms.extend(l2.cpu().tolist())

        total += labels.size(0)
        clean_correct += int(is_clean_correct.sum().item())
        robust_correct += int((is_clean_correct & is_adv_correct).sum().item())

    if was_training:
        model.train()

    asr = 1.0 - (robust_correct / max(clean_correct, 1))
    return {
        "clean_accuracy": clean_correct / max(total, 1),
        "robust_accuracy": robust_correct / max(total, 1),
        "attack_success_rate": float(asr),
        "mean_l2_perturbation": float(np.mean(l2_norms)) if l2_norms else 0.0,
    }


def compute_semantic_attack_asr(
    model: nn.Module,
    dataset: CodeMalwareDataset,
    vocab: Code2VecVocabulary,
    attack,
    max_samples: int = 40,
    max_contexts: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Evaluate problem-space AST attack on correctly classified test samples.
    Verifies syntactic validity of every generated adversarial program.
    """
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()

    evaluated_clean_correct = 0
    flipped_count = 0
    valid_syntax_count = 0
    edit_counts: List[int] = []

    for idx in range(min(len(dataset), max_samples)):
        ctx, mask, label_t, _ = dataset[idx]
        label = int(label_t.item())
        source = dataset.sources[idx]

        with torch.no_grad():
            logits, _ = model(ctx.unsqueeze(0).to(device), mask=mask.unsqueeze(0).to(device))
            pred = int(logits.argmax(dim=1).item())

        if pred != label:
            continue

        evaluated_clean_correct += 1
        adv_source, flipped, edits = attack.attack(source, label)
        edit_counts.append(edits)

        try:
            ast.parse(adv_source)
            valid_syntax_count += 1
        except SyntaxError:
            pass

        if flipped:
            flipped_count += 1

    if was_training:
        model.train()

    return {
        "evaluated_clean_correct": evaluated_clean_correct,
        "attack_success_rate": flipped_count / max(evaluated_clean_correct, 1),
        "syntax_validity_rate": valid_syntax_count / max(evaluated_clean_correct, 1),
        "avg_ast_edits": float(np.mean(edit_counts)) if edit_counts else 0.0,
    }


def compute_certified_path_accuracy(
    certified_model: PathAblationCertifiedCode2Vec,
    loader: DataLoader,
    radii: List[int] = [0, 1, 2, 3],
    num_samples: int = 100,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Compute certified accuracy at discrete AST path-edit radii `r`.
    A sample is certified at radius `r` if it is correctly classified and
    its certified radius >= `r`.
    """
    device = device or next(certified_model.parameters()).device
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_radii: List[int] = []

    for batch in loader:
        ctx, mask, labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        preds, _, cert_r = certified_model(ctx, mask=mask, num_samples=num_samples)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_radii.extend(cert_r.cpu().tolist())

    total = max(len(all_labels), 1)
    abstained = sum(1 for p in all_preds if p == -1)
    results: Dict[str, float] = {
        "abstain_rate": abstained / total,
        "mean_certified_radius": float(np.mean(all_radii)) if all_radii else 0.0,
    }
    for r in radii:
        cert_correct = sum(
            1 for p, y, cr in zip(all_preds, all_labels, all_radii)
            if p == y and cr >= r
        )
        results[f"certified_acc_r{r}"] = cert_correct / total
    return results


def compute_transferability(
    source_model: nn.Module,
    target_model: nn.Module,
    dataset: CodeMalwareDataset,
    vocab: Code2VecVocabulary,
    semantic_attack,
    max_samples: int = 40,
    max_contexts: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Generate problem-space adversarial examples on `source_model` and measure
    what fraction also fool `target_model`.
    """
    device = device or next(source_model.parameters()).device
    source_model.eval()
    target_model.eval()

    source_fooled = 0
    target_fooled = 0

    for idx in range(min(len(dataset), max_samples)):
        ctx, mask, label_t, _ = dataset[idx]
        label = int(label_t.item())
        source = dataset.sources[idx]

        with torch.no_grad():
            s_pred = int(source_model(ctx.unsqueeze(0).to(device), mask=mask.unsqueeze(0).to(device))[0].argmax(1).item())
            t_pred = int(target_model(ctx.unsqueeze(0).to(device), mask=mask.unsqueeze(0).to(device))[0].argmax(1).item())

        if s_pred != label or t_pred != label:
            continue

        adv_source, flipped_src, _ = semantic_attack.attack(source, label)
        if not flipped_src:
            continue
        source_fooled += 1

        adv_ctx, adv_mask = vocab.encode_source(adv_source, max_contexts=max_contexts)
        with torch.no_grad():
            t_adv_pred = int(
                target_model(
                    adv_ctx.unsqueeze(0).to(device),
                    mask=adv_mask.unsqueeze(0).to(device),
                )[0].argmax(1).item()
            )
        if t_adv_pred != label:
            target_fooled += 1

    return {
        "source_fooled": source_fooled,
        "target_fooled": target_fooled,
        "transfer_rate": target_fooled / max(source_fooled, 1),
    }
