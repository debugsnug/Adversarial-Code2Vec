"""
Adversarial Attacks on Code2Vec Malware Classifier.
Trains a real Code2Vec model on AST path contexts and evaluates FGSM, PGD, C&W,
and functionality-preserving semantic AST attacks.
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from attacks.gradient_attacks import CWAttack, FGSMAttack, PGDAttack
from attacks.semantic_attacks import SemanticCombinedAttack
from data.dataset import build_datasets, make_loader
from evaluation.robustness_metrics import (
    compute_clean_metrics,
    compute_gradient_attack_asr,
    compute_semantic_attack_asr,
)
from models.code2vec_model import RobustCode2Vec
from training.trainer import StandardTrainer


def run_attack_suite(num_samples: int = 360, epochs: int = 12, seed: int = 42):
    """Run real attack evaluation on trained Code2Vec."""
    print("=" * 80)
    print("Adversarial Attack Evaluation on Code2Vec")
    print("=" * 80)

    torch.manual_seed(seed)
    max_contexts = 96
    data = build_datasets(num_samples=num_samples, max_contexts=max_contexts, seed=seed)
    vocab = data["vocab"]
    train_loader = make_loader(data["train"], batch_size=32, shuffle=True)
    val_loader = make_loader(data["val"], batch_size=32, shuffle=False)
    test_loader = make_loader(data["test"], batch_size=32, shuffle=False)

    model = RobustCode2Vec(
        vocab_size=vocab.token_vocab_size,
        path_vocab_size=vocab.path_vocab_size,
        embedding_dim=64,
        max_contexts=max_contexts,
        num_classes=2,
    )
    StandardTrainer(model, lr=2e-3).fit(train_loader, val_loader, epochs=epochs)
    clean_metrics = compute_clean_metrics(model, test_loader)
    print(f"Clean Test Accuracy: {clean_metrics['accuracy']:.2%} | F1: {clean_metrics['f1']:.3f}")

    epsilons = [0.05, 0.1, 0.25, 0.5, 0.8]
    results = {}

    print(f"\n{'Epsilon':<12} {'FGSM ASR':<15} {'PGD ASR':<15} {'C&W ASR':<15} {'Avg ASR':<15}")
    print("-" * 70)

    for eps in epsilons:
        fgsm_res = compute_gradient_attack_asr(model, test_loader, FGSMAttack(model, epsilon=eps))
        pgd_res = compute_gradient_attack_asr(
            model, test_loader, PGDAttack(model, epsilon=eps, steps=10, alpha=max(eps / 4.0, 0.005))
        )
        cw_res = compute_gradient_attack_asr(
            model, test_loader, CWAttack(model, c=max(eps * 10.0, 0.2), steps=40)
        )

        fgsm_rate = fgsm_res["attack_success_rate"]
        pgd_rate = pgd_res["attack_success_rate"]
        cw_rate = cw_res["attack_success_rate"]
        avg_rate = (fgsm_rate + pgd_rate + cw_rate) / 3.0

        results[eps] = {
            "fgsm": fgsm_rate,
            "pgd": pgd_rate,
            "cw": cw_rate,
            "average": avg_rate,
        }
        print(f"{eps:<12.2f} {fgsm_rate:<15.2%} {pgd_rate:<15.2%} {cw_rate:<15.2%} {avg_rate:<15.2%}")

    # Evaluate functionality-preserving problem-space attack
    sem_attack = SemanticCombinedAttack(
        model, vocab, max_renames=3, max_injections=2, max_contexts=max_contexts
    )
    sem_res = compute_semantic_attack_asr(
        model, data["test"], vocab, sem_attack, max_samples=30, max_contexts=max_contexts
    )
    print(
        f"\nProblem-Space Semantic Attack (AST Renaming + Opaque Dead Code): "
        f"ASR={sem_res['attack_success_rate']:.2%}, "
        f"Syntax Valid={sem_res['syntax_validity_rate']:.2%}, "
        f"Avg Edits={sem_res['avg_ast_edits']:.2f}"
    )

    # Generate plots from observed results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        epsilons, [results[e]["fgsm"] for e in epsilons],
        marker="o", linewidth=2.5, label="FGSM", color="#3498db",
    )
    axes[0].plot(
        epsilons, [results[e]["pgd"] for e in epsilons],
        marker="s", linewidth=2.5, label="PGD", color="#e74c3c",
    )
    axes[0].plot(
        epsilons, [results[e]["cw"] for e in epsilons],
        marker="^", linewidth=2.5, label="C&W", color="#2ecc71",
    )
    axes[0].set_xlabel("Perturbation Budget (ε)", fontsize=11)
    axes[0].set_ylabel("Attack Success Rate (ASR)", fontsize=11)
    axes[0].set_title("Adversarial Attack Success vs Perturbation", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])

    attack_names = ["FGSM (ε=0.5)", "PGD (ε=0.5)", "C&W", "Semantic AST"]
    attack_rates = [
        results[0.5]["fgsm"],
        results[0.5]["pgd"],
        results[0.5]["cw"],
        sem_res["attack_success_rate"],
    ]
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]
    axes[1].bar(attack_names, attack_rates, color=colors, alpha=0.85, edgecolor="black", linewidth=1.2)
    axes[1].set_ylabel("Attack Success Rate", fontsize=11)
    axes[1].set_title("Attack Comparison on Trained Code2Vec", fontsize=12, fontweight="bold")
    axes[1].set_ylim([0, 1.05])
    axes[1].grid(True, alpha=0.3, axis="y")
    for i, rate in enumerate(attack_rates):
        axes[1].text(i, rate + 0.02, f"{rate:.1%}", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig("adversarial_attacks_results.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved: adversarial_attacks_results.pdf")
    return results


if __name__ == "__main__":
    run_attack_suite()
