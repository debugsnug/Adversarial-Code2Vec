"""
Adversarial Code2Vec Demo: ML-based Malware Detection Robustness
Runs real AST extraction, Code2Vec training, gradient + functionality-preserving
semantic attacks, and certified path-ablation smoothing.
"""

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))

from attacks.gradient_attacks import CWAttack, FGSMAttack, PGDAttack
from attacks.semantic_attacks import SemanticCombinedAttack
from data.dataset import build_datasets, make_loader
from evaluation.robustness_metrics import (
    compute_certified_path_accuracy,
    compute_clean_metrics,
    compute_gradient_attack_asr,
    compute_semantic_attack_asr,
)
from models.code2vec_model import RobustCode2Vec
from models.defense_models import AttentionBoundedCode2Vec, PathAblationCertifiedCode2Vec
from training.adversarial_training import PGDAdversarialTrainer
from training.trainer import StandardTrainer


def main() -> int:
    print("=" * 80)
    print("Adversarial Code2Vec: Real End-to-End Robustness Demo")
    print("=" * 80)

    torch.manual_seed(42)
    max_contexts = 96
    data = build_datasets(num_samples=240, max_contexts=max_contexts, seed=42)
    vocab = data["vocab"]
    train_loader = make_loader(data["train"], batch_size=32, shuffle=True)
    test_loader = make_loader(data["test"], batch_size=32, shuffle=False)

    print(
        f"\n[1] Dataset & AST Extraction\n"
        f"    Train: {len(data['train'])} | Val: {len(data['val'])} | Test: {len(data['test'])}\n"
        f"    Token Vocab: {vocab.token_vocab_size} | Path Vocab: {vocab.path_vocab_size}"
    )

    # Train Standard Model
    std_model = RobustCode2Vec(
        vocab_size=vocab.token_vocab_size,
        path_vocab_size=vocab.path_vocab_size,
        embedding_dim=64,
        max_contexts=max_contexts,
    )
    StandardTrainer(std_model, lr=2e-3).fit(train_loader, epochs=10)
    std_clean = compute_clean_metrics(std_model, test_loader)
    print(f"\n[2] Standard Model Clean Accuracy: {std_clean['accuracy']:.2%} (F1={std_clean['f1']:.3f})")

    # Attack Standard Model
    std_fgsm = compute_gradient_attack_asr(std_model, test_loader, FGSMAttack(std_model, epsilon=0.5))
    std_pgd = compute_gradient_attack_asr(std_model, test_loader, PGDAttack(std_model, epsilon=0.5, steps=10, alpha=0.15))
    std_cw = compute_gradient_attack_asr(std_model, test_loader, CWAttack(std_model, c=5.0, steps=40))
    std_sem = compute_semantic_attack_asr(
        std_model,
        data["test"],
        vocab,
        SemanticCombinedAttack(std_model, vocab, max_renames=3, max_injections=2, max_contexts=max_contexts),
        max_samples=20,
        max_contexts=max_contexts,
    )
    print(
        f"[3] Attacks on Standard Model\n"
        f"    FGSM ASR:        {std_fgsm['attack_success_rate']:.2%}\n"
        f"    PGD ASR:         {std_pgd['attack_success_rate']:.2%}\n"
        f"    C&W ASR:         {std_cw['attack_success_rate']:.2%}\n"
        f"    Semantic AST:    {std_sem['attack_success_rate']:.2%} "
        f"(Syntax Valid: {std_sem['syntax_validity_rate']:.2%})"
    )

    # Train PGD-AT Model + Defenses
    pgd_model = RobustCode2Vec(
        vocab_size=vocab.token_vocab_size,
        path_vocab_size=vocab.path_vocab_size,
        embedding_dim=64,
        max_contexts=max_contexts,
    )
    PGDAdversarialTrainer(
        pgd_model, epsilon=0.5, steps=5, alpha=0.15, path_dropout_prob=0.8, lr=2e-3
    ).fit(train_loader, epochs=10)
    pgd_clean = compute_clean_metrics(pgd_model, test_loader)
    pgd_atk = compute_gradient_attack_asr(pgd_model, test_loader, PGDAttack(pgd_model, epsilon=0.5, steps=10, alpha=0.15))

    attn_model = AttentionBoundedCode2Vec(pgd_model, max_attn_weight=0.12)
    attn_sem = compute_semantic_attack_asr(
        attn_model,
        data["test"],
        vocab,
        SemanticCombinedAttack(attn_model, vocab, max_renames=3, max_injections=2, max_contexts=max_contexts),
        max_samples=20,
        max_contexts=max_contexts,
    )

    cert_model = PathAblationCertifiedCode2Vec(pgd_model, keep_prob=0.15, alpha=0.05)
    cert_res = compute_certified_path_accuracy(cert_model, test_loader, radii=[0, 1, 2], num_samples=80)

    print(
        f"\n[4] Hardened Models\n"
        f"    PGD-AT Clean Acc: {pgd_clean['accuracy']:.2%} | PGD ASR: {pgd_atk['attack_success_rate']:.2%}\n"
        f"    Attn-Bounded Semantic AST ASR: {attn_sem['attack_success_rate']:.2%}\n"
        f"    Path-Certified Acc (r>=1): {cert_res['certified_acc_r1']:.2%} | "
        f"(r>=2): {cert_res['certified_acc_r2']:.2%}"
    )

    print("\n" + "=" * 80)
    print("Demo Complete! Run `python evaluation/benchmark.py` for the full suite.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
