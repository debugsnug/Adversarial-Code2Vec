"""
Adversarial Training: Harden Code2Vec Against Attacks.
Trains a real RobustCode2Vec model with PGD adversarial training + path dropout
and logs clean accuracy, robust accuracy, and loss convergence.
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import build_datasets, make_loader
from models.code2vec_model import RobustCode2Vec
from training.adversarial_training import PGDAdversarialTrainer


def run_adversarial_training(num_samples: int = 360, epochs: int = 15, seed: int = 42):
    """Train robust Code2Vec using real PGD adversarial training."""
    print("=" * 80)
    print("Adversarial Training: Hardening Code2Vec")
    print("=" * 80)

    torch.manual_seed(seed)
    max_contexts = 96
    data = build_datasets(num_samples=num_samples, max_contexts=max_contexts, seed=seed)
    vocab = data["vocab"]
    train_loader = make_loader(data["train"], batch_size=32, shuffle=True)
    test_loader = make_loader(data["test"], batch_size=32, shuffle=False)

    model = RobustCode2Vec(
        vocab_size=vocab.token_vocab_size,
        path_vocab_size=vocab.path_vocab_size,
        embedding_dim=64,
        max_contexts=max_contexts,
        num_classes=2,
    )

    trainer = PGDAdversarialTrainer(
        model, epsilon=0.15, steps=5, alpha=0.04, path_dropout_prob=0.2, lr=2e-3
    )
    history = trainer.fit(train_loader, val_loader=test_loader, epochs=epochs)

    clean_accs = history["clean_acc"]
    robust_accs = history["robust_acc"]
    loss_history = history["loss"]

    print(f"\n{'Epoch':<8} {'Clean Acc':<15} {'Robust Acc':<15} {'Loss':<12}")
    print("-" * 50)
    for epoch in range(epochs):
        if epoch % 2 == 0 or epoch == epochs - 1:
            print(
                f"{epoch + 1:<8} {clean_accs[epoch]:<15.4f} "
                f"{robust_accs[epoch]:<15.4f} {loss_history[epoch]:<12.4f}"
            )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, epochs + 1)

    axes[0].plot(epochs_range, clean_accs, marker="o", linewidth=2.5, label="Clean Accuracy", color="#2ecc71")
    axes[0].plot(epochs_range, robust_accs, marker="s", linewidth=2.5, label="Robust Accuracy (vs PGD)", color="#e74c3c")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Accuracy", fontsize=11)
    axes[0].set_title("Adversarial Training: Clean vs Robust", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0.0, 1.05])

    axes[1].plot(epochs_range, loss_history, marker="o", linewidth=2.5, color="#3498db")
    axes[1].fill_between(epochs_range, loss_history, alpha=0.3, color="#3498db")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Loss", fontsize=11)
    axes[1].set_title("Training Loss Convergence", fontsize=12, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("adversarial_training_results.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved: adversarial_training_results.pdf")

    print(f"\nFinal Clean Accuracy:  {clean_accs[-1]:.4f}")
    print(f"Final Robust Accuracy: {robust_accs[-1]:.4f}")
    return history


if __name__ == "__main__":
    run_adversarial_training()
