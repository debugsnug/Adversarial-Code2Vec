"""
Defense Comparison Experiment:
Compares Standard, PGD-AT, TRADES, Attention-Bounded, and Path-Ablation
Certified Smoothing models on real AST path contexts and generates
defense_comparison.pdf.
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.benchmark import run_benchmark


def run_defense_comparison():
    report = run_benchmark(num_samples=360, epochs=12, embedding_dim=64, max_contexts=96, seed=42)
    models = report["models"]

    names = list(models.keys())
    clean_acc = [models[n]["clean"]["accuracy"] for n in names]
    pgd_asr = [models[n]["pgd"]["attack_success_rate"] for n in names]
    sem_asr = [models[n]["semantic"]["attack_success_rate"] for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width, clean_acc, width, label="Clean Accuracy (↑)", color="#2ecc71", edgecolor="black")
    ax.bar(x, pgd_asr, width, label="PGD ASR (↓)", color="#e74c3c", edgecolor="black")
    ax.bar(x + width, sem_asr, width, label="Semantic AST ASR (↓)", color="#9b59b6", edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim([0, 1.08])
    ax.set_title("Code2Vec Defense Comparison: Clean Accuracy vs Attack Success Rate", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("defense_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved: defense_comparison.pdf")
    return report


if __name__ == "__main__":
    run_defense_comparison()
