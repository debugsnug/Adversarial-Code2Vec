"""
CodeBERTa-small-v1 Robustness Benchmark on CrossVul Python Functions.
Evaluates Standard and PGD-AT CodeBERTa models on clean accuracy, embedding-space
attacks (FGSM, PGD, C&W), and problem-space semantic AST attacks.
"""

import ast
import json
import sys
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from attacks.semantic_attacks import (
    BENIGN_DEAD_BLOCKS,
    BENIGN_REPLACEMENT_IDENTIFIERS,
    _extract_local_identifiers,
    inject_dead_code,
    rename_identifiers,
)
from data.dataset import load_jsonl_corpus
from models.codebert_model import CodeBERTaClassifier


def _pgd_attack_emb(head_model: CodeBERTaClassifier, emb: torch.Tensor, labels: torch.Tensor, eps: float = 0.5, steps: int = 10, alpha: float = 0.15) -> torch.Tensor:
    adv = emb.detach() + torch.empty_like(emb).uniform_(-eps, eps)
    ce = nn.CrossEntropyLoss()
    for _ in range(steps):
        adv_var = adv.detach().requires_grad_(True)
        loss = ce(head_model.forward_from_embeddings(adv_var), labels)
        grad = torch.autograd.grad(loss, adv_var, only_inputs=True)[0]
        with torch.no_grad():
            adv = adv_var + alpha * torch.sign(grad)
            delta = torch.clamp(adv - emb, -eps, eps)
            adv = emb + delta
    return adv.detach()


def _fgsm_attack_emb(head_model: CodeBERTaClassifier, emb: torch.Tensor, labels: torch.Tensor, eps: float = 0.5) -> torch.Tensor:
    emb_var = emb.detach().requires_grad_(True)
    loss = nn.CrossEntropyLoss()(head_model.forward_from_embeddings(emb_var), labels)
    grad = torch.autograd.grad(loss, emb_var, only_inputs=True)[0]
    return (emb + eps * torch.sign(grad)).detach()


def _train_head(model: CodeBERTaClassifier, train_embs: torch.Tensor, train_lbls: torch.Tensor, epochs: int = 25, adv_train: bool = False) -> None:
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    ds = TensorDataset(train_embs, train_lbls)
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    for _ in range(epochs):
        model.classifier.train()
        for x, y in loader:
            opt.zero_grad()
            if adv_train:
                model.classifier.eval()
                x_adv = _pgd_attack_emb(model, x, y, eps=0.5, steps=5, alpha=0.15)
                model.classifier.train()
                loss = 0.5 * ce(model.forward_from_embeddings(x), y) + 0.5 * ce(model.forward_from_embeddings(x_adv), y)
            else:
                loss = ce(model.forward_from_embeddings(x), y)
            loss.backward()
            opt.step()


def _eval_semantic_codebert(model: CodeBERTaClassifier, sources: List[str], labels: List[int], max_samples: int = 25) -> dict:
    model.eval()
    evaluated = 0
    flipped = 0
    valid_syntax = 0

    for src, lbl in zip(sources[:max_samples], labels[:max_samples]):
        emb0 = model.encode_sources([src])
        with torch.no_grad():
            pred0 = int(model.forward_from_embeddings(emb0).argmax(1).item())
        if pred0 != lbl:
            continue
        evaluated += 1

        # Try greedy identifier renaming + opaque-predicate injection
        cur = src
        cur_prob = float(torch.softmax(model.forward_from_embeddings(emb0), dim=1)[0, lbl].item())
        is_flipped = False

        try:
            cands = _extract_local_identifiers(ast.parse(cur))[:2]
        except SyntaxError:
            cands = []

        for orig in cands:
            for rep in BENIGN_REPLACEMENT_IDENTIFIERS[:3]:
                if rep == orig:
                    continue
                try:
                    cand = rename_identifiers(cur, {orig: rep})
                except SyntaxError:
                    continue
                e = model.encode_sources([cand])
                with torch.no_grad():
                    probs = torch.softmax(model.forward_from_embeddings(e), dim=1)[0]
                if int(probs.argmax().item()) != lbl:
                    cur = cand
                    is_flipped = True
                    break
                if float(probs[lbl].item()) < cur_prob:
                    cur = cand
                    cur_prob = float(probs[lbl].item())
            if is_flipped:
                break

        if not is_flipped:
            for blk in BENIGN_DEAD_BLOCKS[:3]:
                try:
                    cand = inject_dead_code(cur, blk, use_opaque_predicate=True)
                except SyntaxError:
                    continue
                e = model.encode_sources([cand])
                with torch.no_grad():
                    probs = torch.softmax(model.forward_from_embeddings(e), dim=1)[0]
                if int(probs.argmax().item()) != lbl:
                    cur = cand
                    is_flipped = True
                    break

        try:
            ast.parse(cur)
            valid_syntax += 1
        except SyntaxError:
            pass
        if is_flipped:
            flipped += 1

    return {
        "evaluated_clean_correct": evaluated,
        "attack_success_rate": flipped / max(evaluated, 1),
        "syntax_validity_rate": valid_syntax / max(evaluated, 1),
    }


def run_codebert_benchmark(seed: int = 42):
    torch.manual_seed(seed)
    sources, labels = load_jsonl_corpus("data/dataset.jsonl", seed=seed)
    n = len(sources)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_src, train_lbl = sources[:n_train], labels[:n_train]
    test_src, test_lbl = sources[n_train + n_val :], labels[n_train + n_val :]

    base = CodeBERTaClassifier()
    print(f"Encoding {len(train_src)} train + {len(test_src)} test samples with CodeBERTa-small-v1...")
    train_embs = base.encode_sources(train_src, batch_size=16)
    test_embs = base.encode_sources(test_src, batch_size=16)
    train_y = torch.tensor(train_lbl, dtype=torch.long)
    test_y = torch.tensor(test_lbl, dtype=torch.long)

    results = {}
    for name, adv in [("CodeBERTa-Std", False), ("CodeBERTa-PGD-AT", True)]:
        mdl = CodeBERTaClassifier()
        _train_head(mdl, train_embs, train_y, epochs=25, adv_train=adv)
        mdl.eval()

        with torch.no_grad():
            logits = mdl.forward_from_embeddings(test_embs)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            clean_acc = float(accuracy_score(test_lbl, preds.tolist()))
            clean_f1 = float(f1_score(test_lbl, preds.tolist(), zero_division=0))
            clean_auc = float(roc_auc_score(test_lbl, probs[:, 1].tolist()))

        is_clean = preds == test_y
        clean_cnt = int(is_clean.sum().item())

        fgsm_emb = _fgsm_attack_emb(mdl, test_embs, test_y, eps=0.5)
        pgd_emb = _pgd_attack_emb(mdl, test_embs, test_y, eps=0.5, steps=10, alpha=0.15)
        with torch.no_grad():
            fgsm_ok = int(((mdl.forward_from_embeddings(fgsm_emb).argmax(1) == test_y) & is_clean).sum().item())
            pgd_ok = int(((mdl.forward_from_embeddings(pgd_emb).argmax(1) == test_y) & is_clean).sum().item())

        fgsm_asr = 1.0 - (fgsm_ok / max(clean_cnt, 1))
        pgd_asr = 1.0 - (pgd_ok / max(clean_cnt, 1))
        sem_res = _eval_semantic_codebert(mdl, test_src, test_lbl, max_samples=25)

        results[name] = {
            "clean_accuracy": clean_acc,
            "f1": clean_f1,
            "roc_auc": clean_auc,
            "fgsm_asr": fgsm_asr,
            "pgd_asr": pgd_asr,
            "semantic": sem_res,
        }
        print(
            f"{name:<18} | Clean Acc: {clean_acc:.2%} | F1: {clean_f1:.3f} | "
            f"AUC: {clean_auc:.3f} | FGSM ASR: {fgsm_asr:.2%} | PGD ASR: {pgd_asr:.2%} | "
            f"Semantic ASR: {sem_res['attack_success_rate']:.2%}"
        )

    Path("codebert_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved codebert_results.json")
    return results


if __name__ == "__main__":
    run_codebert_benchmark()
