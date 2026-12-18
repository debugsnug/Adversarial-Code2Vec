"""
Black-Box Genetic Algorithm Attack on Code2Vec.
Evolves a population of functionality-preserving AST transformations
(identifier renaming + opaque-predicate dead-code injection) using only
model output probabilities.
"""

import ast
import random
from typing import List, Tuple
import torch

from attacks.semantic_attacks import (
    BENIGN_DEAD_BLOCKS,
    BENIGN_REPLACEMENT_IDENTIFIERS,
    _extract_local_identifiers,
    _score_source,
    inject_dead_code,
    rename_identifiers,
)
from data.ast_extractor import Code2VecVocabulary


class GeneticSemanticAttack:
    """Black-box evolutionary search over semantics-preserving AST edits."""

    def __init__(
        self,
        model: torch.nn.Module,
        vocab: Code2VecVocabulary,
        population_size: int = 8,
        generations: int = 5,
        max_contexts: int = 128,
        seed: int = 42,
    ):
        self.model = model
        self.vocab = vocab
        self.population_size = population_size
        self.generations = generations
        self.max_contexts = max_contexts
        self.rng = random.Random(seed)

    def _mutate(self, source: str) -> str:
        """Apply one random semantics-preserving AST mutation."""
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return source

        candidates = _extract_local_identifiers(tree)
        if candidates and self.rng.random() < 0.6:
            orig = self.rng.choice(candidates)
            rep = self.rng.choice(BENIGN_REPLACEMENT_IDENTIFIERS)
            if orig != rep:
                try:
                    return rename_identifiers(source, {orig: rep})
                except SyntaxError:
                    pass

        block = self.rng.choice(BENIGN_DEAD_BLOCKS)
        try:
            return inject_dead_code(source, block, use_opaque_predicate=True)
        except SyntaxError:
            return source

    def attack(self, source: str, true_label: int) -> Tuple[str, bool, int]:
        """Returns (best_adversarial_source, flipped, generation_found)."""
        was_training = self.model.training
        self.model.eval()

        population: List[str] = [self._mutate(source) for _ in range(self.population_size)]
        best_src = source
        best_pred, best_prob = _score_source(
            self.model, self.vocab, source, true_label, self.max_contexts
        )

        for gen in range(1, self.generations + 1):
            scored: List[Tuple[float, int, str]] = []
            for cand in population:
                pred, prob = _score_source(
                    self.model, self.vocab, cand, true_label, self.max_contexts
                )
                scored.append((prob, pred, cand))
                if prob < best_prob:
                    best_prob = prob
                    best_pred = pred
                    best_src = cand
                if pred != true_label:
                    if was_training:
                        self.model.train()
                    return cand, True, gen

            scored.sort(key=lambda x: x[0])
            elites = [item[2] for item in scored[: max(2, self.population_size // 2)]]
            next_pop = list(elites)
            while len(next_pop) < self.population_size:
                parent = self.rng.choice(elites)
                next_pop.append(self._mutate(parent))
            population = next_pop

        if was_training:
            self.model.train()
        return best_src, (best_pred != true_label), self.generations
