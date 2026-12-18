# Adversarial Code2Vec: Robustness of ML-based Malware Detection

## Overview
Study and defend against adversarial attacks on code embedding-based malware classifiers.

## Novel Contributions
1. **Adversarial Attacks on Code2Vec** - Novel attack methods for malware detectors
2. **Defense Mechanisms** - Hardening code embeddings against perturbations
3. **Robustness Metrics** - New evaluation framework for code classifier robustness
4. **Functionality-Preserving Perturbations** - Attacks that preserve binary behavior

## Architecture
```
Adversarial_Code2Vec/
├── models/
│   ├── code2vec_model.py      # Code2Vec embedding model
│   ├── malware_classifier.py  # Malware detection classifier
│   └── defense_models.py      # Robust variants
├── training/
│   ├── trainer.py             # Standard training
│   ├── adversarial_training.py# Adversarial robustness training
│   └── defense_mechanisms.py  # Defense implementations
├── attacks/
│   ├── gradient_attacks.py    # FGSM, PGD, C&W
│   ├── semantic_attacks.py    # Semantic-preserving attacks
│   └── genetic_attacks.py     # Genetic algorithm attacks
├── evaluation/
│   ├── robustness_metrics.py  # Attack success rate, certified defense
│   └── benchmark.py           # Comparison framework
├── experiments/
│   ├── run_attacks.py         # Run adversarial attacks
│   ├── train_robust.py        # Adversarial training
│   └── defense_comparison.py  # Compare defense methods
└── config/
    └── attack_config.yaml
```

## Quick Start
```bash
pip install -r requirements.txt
python demo.py
python experiments/run_attacks.py
```

## Expected Results
- **Clean accuracy**: 88-90%
- **Attack success rate**: 40-50% (baseline)
- **Robust accuracy**: 82-85% (with defense)

## Papers
1. IEEE S&P: Adversarial attacks on malware classifiers
2. ACSAC: Defense mechanisms for code embeddings
3. IEEE TOPS: Comprehensive robustness benchmark
