"""
Ablation Studies for Adversarial Code2Vec:
1. Certified Path-Ablation Smoothing `keep_prob` trade-off (0.10, 0.15, 0.25, 0.50).
2. Adaptive Attack Evaluation against Static DeadCodeSanitizer:
   `if False:` dead code (sanitizable) vs opaque predicate `if len([1, 2]) > 5:` (evades sanitizer).
"""

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from attacks.semantic_attacks import DeadCodeInjectionAttack
from data.dataset import build_datasets, make_loader
from evaluation.robustness_metrics import compute_certified_path_accuracy, compute_semantic_attack_asr
from models.code2vec_model import RobustCode2Vec
from models.defense_models import PathAblationCertifiedCode2Vec
from training.adversarial_training import PGDAdversarialTrainer
from training.defense_mechanisms import DeadCodeSanitizer
from training.trainer import StandardTrainer


def run_ablations(seed: int = 42, epochs: int = 12, max_contexts: int = 160):
    torch.manual_seed(seed)
    data = build_datasets(max_contexts=max_contexts, seed=seed)
    vocab = data["vocab"]
    train_loader = make_loader(data["train"], batch_size=32, shuffle=True)
    test_loader = make_loader(data["test"], batch_size=32, shuffle=False)

    # 1. Ablation on Path-Ablation Certified Smoothing keep_prob
    pgd_model = RobustCode2Vec(
        vocab_size=vocab.token_vocab_size,
        path_vocab_size=vocab.path_vocab_size,
        embedding_dim=64,
        max_contexts=max_contexts,
    )
    PGDAdversarialTrainer(
        pgd_model, epsilon=0.5, steps=5, alpha=0.15, path_dropout_prob=0.8, lr=2e-3
    ).fit(train_loader, epochs=epochs)

    keep_probs = [0.10, 0.15, 0.25, 0.50]
    cert_ablation = {}
    print("=" * 72)
    print("Ablation 1: Path-Ablation Certified Smoothing keep_prob")
    print("=" * 72)
    for kp in keep_probs:
        cert = PathAblationCertifiedCode2Vec(pgd_model, keep_prob=kp, alpha=0.05)
        res = compute_certified_path_accuracy(cert, test_loader, radii=[0, 1, 2, 3], num_samples=60)
        cert_ablation[str(kp)] = res
        print(
            f"keep_prob={kp:.2f} | r=0: {res['certified_acc_r0']:.2%} | "
            f"r=1: {res['certified_acc_r1']:.2%} | r=2: {res['certified_acc_r2']:.2%} | "
            f"r=3: {res['certified_acc_r3']:.2%} | abstain: {res['abstain_rate']:.2%}"
        )

    # 2. Adaptive Attack Evaluation against DeadCodeSanitizer
    std_model = RobustCode2Vec(
        vocab_size=vocab.token_vocab_size,
        path_vocab_size=vocab.path_vocab_size,
        embedding_dim=64,
        max_contexts=max_contexts,
    )
    StandardTrainer(std_model, lr=2e-3).fit(train_loader, epochs=epochs)

    trivial_atk = DeadCodeInjectionAttack(
        std_model, vocab, max_injections=3, use_opaque_predicate=False, max_contexts=max_contexts
    )
    opaque_atk = DeadCodeInjectionAttack(
        std_model, vocab, max_injections=3, use_opaque_predicate=True, max_contexts=max_contexts
    )

    trivial_raw = compute_semantic_attack_asr(
        std_model, data["test"], vocab, trivial_atk, max_samples=40, max_contexts=max_contexts
    )
    opaque_raw = compute_semantic_attack_asr(
        std_model, data["test"], vocab, opaque_atk, max_samples=40, max_contexts=max_contexts
    )

    # Measure survival after static DeadCodeSanitizer
    class _SanitizedWrapper:
        def __init__(self, inner):
            self.inner = inner

        def attack(self, source: str, true_label: int):
            adv_src, _, edits = self.inner.attack(source, true_label)
            sanitized = DeadCodeSanitizer.sanitize(adv_src)
            ctx, msk = vocab.encode_source(sanitized, max_contexts=max_contexts)
            with torch.no_grad():
                pred = int(std_model(ctx.unsqueeze(0), mask=msk.unsqueeze(0))[0].argmax(1).item())
            return sanitized, (pred != true_label), edits

    trivial_post = compute_semantic_attack_asr(
        std_model, data["test"], vocab, _SanitizedWrapper(trivial_atk), max_samples=40, max_contexts=max_contexts
    )
    opaque_post = compute_semantic_attack_asr(
        std_model, data["test"], vocab, _SanitizedWrapper(opaque_atk), max_samples=40, max_contexts=max_contexts
    )

    adaptive_results = {
        "trivial_deadcode_no_sanitizer": trivial_raw,
        "trivial_deadcode_with_sanitizer": trivial_post,
        "opaque_predicate_no_sanitizer": opaque_raw,
        "opaque_predicate_with_sanitizer": opaque_post,
    }
    print("\n" + "=" * 72)
    print("Ablation 2: Static DeadCodeSanitizer vs Adaptive Opaque-Predicate Attack")
    print("=" * 72)
    print(f"Trivial `if False:` ASR (no sanitizer):   {trivial_raw['attack_success_rate']:.2%}")
    print(f"Trivial `if False:` ASR (with sanitizer): {trivial_post['attack_success_rate']:.2%}")
    print(f"Adaptive Opaque ASR (no sanitizer):       {opaque_raw['attack_success_rate']:.2%}")
    print(f"Adaptive Opaque ASR (with sanitizer):     {opaque_post['attack_success_rate']:.2%}")

    # Plot Certified Radius Ablation
    fig, ax = plt.subplots(figsize=(8, 4.5))
    radii = [0, 1, 2, 3]
    for kp in keep_probs:
        vals = [cert_ablation[str(kp)][f"certified_acc_r{r}"] for r in radii]
        ax.plot(radii, vals, marker="o", linewidth=2, label=f"keep_prob={kp}")
    ax.set_xticks(radii)
    ax.set_xlabel("Certified AST Path-Edit Radius (r)")
    ax.set_ylabel("Certified Accuracy")
    ax.set_title("Certified Accuracy vs. AST Path-Edit Radius")
    ax.set_ylim([0, 1.0])
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("certified_ablation.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    out = {"certified_ablation": cert_ablation, "adaptive_sanitizer_ablation": adaptive_results}
    Path("ablation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved ablation_results.json and certified_ablation.pdf")
    return out


if __name__ == "__main__":
    run_ablations()
