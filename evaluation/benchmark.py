"""
End-to-End & Multi-Seed Robustness Benchmark for Adversarial Code2Vec.
Trains Standard, PGD-AT, TRADES, Attention-Bounded, Path-Certified Code2Vec,
and a BiGRU sequence baseline across multiple seeds, reporting mean +/- std.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from attacks.genetic_attacks import GeneticSemanticAttack
from attacks.gradient_attacks import CWAttack, FGSMAttack, PGDAttack
from attacks.semantic_attacks import SemanticCombinedAttack
from data.dataset import build_datasets, make_loader
from evaluation.robustness_metrics import (
    compute_certified_path_accuracy,
    compute_clean_metrics,
    compute_gradient_attack_asr,
    compute_semantic_attack_asr,
    compute_transferability,
)
from models.baseline_models import BiGRUPathClassifier
from models.code2vec_model import RobustCode2Vec
from models.defense_models import AttentionBoundedCode2Vec, PathAblationCertifiedCode2Vec
from training.adversarial_training import PGDAdversarialTrainer, TRADESTrainer
from training.trainer import StandardTrainer


def run_benchmark(
    num_samples: int = 722,
    epochs: int = 12,
    embedding_dim: int = 64,
    max_contexts: int = 160,
    seed: int = 42,
    save_json: bool = True,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    data = build_datasets(
        num_samples=num_samples,
        max_contexts=max_contexts,
        seed=seed,
    )
    vocab = data["vocab"]
    train_loader = make_loader(data["train"], batch_size=32, shuffle=True)
    val_loader = make_loader(data["val"], batch_size=32, shuffle=False)
    test_loader = make_loader(data["test"], batch_size=32, shuffle=False)

    def make_model() -> RobustCode2Vec:
        return RobustCode2Vec(
            vocab_size=vocab.token_vocab_size,
            path_vocab_size=vocab.path_vocab_size,
            embedding_dim=embedding_dim,
            max_contexts=max_contexts,
            num_classes=2,
        )

    print("=" * 92)
    print(f"Adversarial Code2Vec Benchmark (seed={seed})")
    print(
        f"Dataset: {len(data['train'])} train / {len(data['val'])} val / {len(data['test'])} test | "
        f"Token vocab: {vocab.token_vocab_size} | Path vocab: {vocab.path_vocab_size}"
    )

    std_model = make_model()
    StandardTrainer(std_model, lr=2e-3).fit(train_loader, val_loader, epochs=epochs)

    pgd_model = make_model()
    PGDAdversarialTrainer(
        pgd_model, epsilon=0.5, steps=5, alpha=0.15, path_dropout_prob=0.8, lr=2e-3
    ).fit(train_loader, val_loader, epochs=epochs)

    trades_model = make_model()
    TRADESTrainer(trades_model, epsilon=0.5, steps=5, alpha=0.15, beta=2.0, lr=2e-3).fit(
        train_loader, val_loader, epochs=epochs
    )

    bigru_model = BiGRUPathClassifier(
        vocab_size=vocab.token_vocab_size,
        path_vocab_size=vocab.path_vocab_size,
        embedding_dim=embedding_dim,
        max_contexts=max_contexts,
        num_classes=2,
    )
    StandardTrainer(bigru_model, lr=2e-3).fit(train_loader, val_loader, epochs=epochs)

    attn_model = AttentionBoundedCode2Vec(pgd_model, max_attn_weight=0.12)
    cert_model = PathAblationCertifiedCode2Vec(pgd_model, keep_prob=0.15, alpha=0.05)

    models = {
        "Standard": std_model,
        "PGD-AT": pgd_model,
        "TRADES": trades_model,
        "Attn-Bounded": attn_model,
        "BiGRU-Base": bigru_model,
    }

    report: Dict[str, object] = {"seed": seed, "models": {}}

    print(
        f"\n{'Model':<14} {'Clean Acc':<11} {'F1':<8} {'FGSM ASR':<10} "
        f"{'PGD ASR':<10} {'C&W ASR':<10} {'Sem ASR':<10} {'Gen ASR':<10}"
    )
    print("-" * 92)

    for name, mdl in models.items():
        clean = compute_clean_metrics(mdl, test_loader)
        fgsm = compute_gradient_attack_asr(mdl, test_loader, FGSMAttack(mdl, epsilon=0.5))
        pgd = compute_gradient_attack_asr(mdl, test_loader, PGDAttack(mdl, epsilon=0.5, steps=10, alpha=0.15))
        cw = compute_gradient_attack_asr(mdl, test_loader, CWAttack(mdl, c=5.0, steps=40))
        sem = compute_semantic_attack_asr(
            mdl,
            data["test"],
            vocab,
            SemanticCombinedAttack(mdl, vocab, max_renames=3, max_injections=2, max_contexts=max_contexts),
            max_samples=40,
            max_contexts=max_contexts,
        )
        gen = compute_semantic_attack_asr(
            mdl,
            data["test"],
            vocab,
            GeneticSemanticAttack(mdl, vocab, population_size=6, generations=4, max_contexts=max_contexts),
            max_samples=25,
            max_contexts=max_contexts,
        )

        report["models"][name] = {
            "clean": clean,
            "fgsm": fgsm,
            "pgd": pgd,
            "cw": cw,
            "semantic": sem,
            "genetic": gen,
        }

        print(
            f"{name:<14} {clean['accuracy']:<11.2%} {clean['f1']:<8.3f} "
            f"{fgsm['attack_success_rate']:<10.2%} {pgd['attack_success_rate']:<10.2%} "
            f"{cw['attack_success_rate']:<10.2%} {sem['attack_success_rate']:<10.2%} "
            f"{gen['attack_success_rate']:<10.2%}"
        )

    cert_res = compute_certified_path_accuracy(cert_model, test_loader, radii=[0, 1, 2, 3], num_samples=80)
    report["certified_path_smoothing"] = cert_res
    print(
        f"\nPath-Ablation Certified Smoothing: "
        f"r=0: {cert_res['certified_acc_r0']:.2%}, "
        f"r=1: {cert_res['certified_acc_r1']:.2%}, "
        f"r=2: {cert_res['certified_acc_r2']:.2%}, "
        f"r=3: {cert_res['certified_acc_r3']:.2%}, "
        f"abstain: {cert_res['abstain_rate']:.2%}"
    )

    transfer_pgd = compute_transferability(
        std_model,
        pgd_model,
        data["test"],
        vocab,
        SemanticCombinedAttack(std_model, vocab, max_renames=3, max_injections=2, max_contexts=max_contexts),
        max_samples=40,
        max_contexts=max_contexts,
    )
    transfer_bigru = compute_transferability(
        std_model,
        bigru_model,
        data["test"],
        vocab,
        SemanticCombinedAttack(std_model, vocab, max_renames=3, max_injections=2, max_contexts=max_contexts),
        max_samples=40,
        max_contexts=max_contexts,
    )
    report["transferability_std_to_pgd"] = transfer_pgd
    report["transferability_std_to_bigru"] = transfer_bigru
    print(
        f"Semantic Transferability: Std->PGD-AT: {transfer_pgd['transfer_rate']:.2%} | "
        f"Std->BiGRU: {transfer_bigru['transfer_rate']:.2%}"
    )

    if save_json:
        Path("evaluation_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_multi_seed_benchmark(seeds: List[int] = [42, 123, 456]) -> Dict[str, object]:
    """Run benchmark across multiple seeds and aggregate mean +/- std."""
    runs = [run_benchmark(seed=s, save_json=(s == seeds[0])) for s in seeds]
    model_names = list(runs[0]["models"].keys())

    summary: Dict[str, object] = {"seeds": seeds, "models": {}, "certified_path_smoothing": {}}

    print("\n" + "=" * 96)
    print(f"MULTI-SEED SUMMARY (seeds={seeds}, mean +/- std)")
    print("=" * 96)
    print(
        f"{'Model':<14} {'Clean Acc':<16} {'FGSM ASR':<16} {'PGD ASR':<16} "
        f"{'Sem ASR':<16} {'Gen ASR':<16}"
    )
    print("-" * 96)

    for name in model_names:
        agg = {}
        for metric_group, metric_key in [
            ("clean", "accuracy"),
            ("clean", "f1"),
            ("clean", "roc_auc"),
            ("fgsm", "attack_success_rate"),
            ("pgd", "attack_success_rate"),
            ("cw", "attack_success_rate"),
            ("semantic", "attack_success_rate"),
            ("genetic", "attack_success_rate"),
        ]:
            vals = [r["models"][name][metric_group][metric_key] for r in runs]
            agg[f"{metric_group}_{metric_key}"] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }
        summary["models"][name] = agg
        print(
            f"{name:<14} "
            f"{agg['clean_accuracy']['mean']:.1%}+/-{agg['clean_accuracy']['std']:.1%}   "
            f"{agg['fgsm_attack_success_rate']['mean']:.1%}+/-{agg['fgsm_attack_success_rate']['std']:.1%}   "
            f"{agg['pgd_attack_success_rate']['mean']:.1%}+/-{agg['pgd_attack_success_rate']['std']:.1%}   "
            f"{agg['semantic_attack_success_rate']['mean']:.1%}+/-{agg['semantic_attack_success_rate']['std']:.1%}   "
            f"{agg['genetic_attack_success_rate']['mean']:.1%}+/-{agg['genetic_attack_success_rate']['std']:.1%}"
        )

    for k in ["certified_acc_r0", "certified_acc_r1", "certified_acc_r2", "certified_acc_r3", "abstain_rate"]:
        vals = [r["certified_path_smoothing"][k] for r in runs]
        summary["certified_path_smoothing"][k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
        }

    Path("evaluation_results_multiseed.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved multi-seed summary to evaluation_results_multiseed.json")
    return summary


if __name__ == "__main__":
    run_multi_seed_benchmark()
