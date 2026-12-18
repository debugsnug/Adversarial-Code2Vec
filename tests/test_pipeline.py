"""
Unit and integration tests for Adversarial Code2Vec.
"""

import ast
import sys
from pathlib import Path
import unittest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from attacks.gradient_attacks import CWAttack, FGSMAttack, PGDAttack, UniversalAdversarialPerturbation
from attacks.semantic_attacks import inject_dead_code, rename_identifiers
from data.ast_extractor import Code2VecVocabulary, extract_path_contexts
from data.dataset import build_datasets, make_loader
from models.code2vec_model import CertifiedDefenseCode2Vec, RobustCode2Vec
from models.defense_models import AttentionBoundedCode2Vec, PathAblationCertifiedCode2Vec
from training.defense_mechanisms import DeadCodeSanitizer


class TestAdversarialCode2Vec(unittest.TestCase):
    def setUp(self):
        self.sample_code = (
            "def add_items(records, offset=1):\n"
            "    total = 0\n"
            "    for x in records:\n"
            "        total += x + offset\n"
            "    return total\n"
        )

    def test_ast_extraction_and_vocab(self):
        ctxs = extract_path_contexts(self.sample_code, max_contexts=32)
        self.assertGreater(len(ctxs), 0)
        vocab = Code2VecVocabulary().fit([ctxs])
        tensor, mask = vocab.encode_source(self.sample_code, max_contexts=32)
        self.assertEqual(tensor.shape, (32, 3))
        self.assertEqual(mask.shape, (32,))
        self.assertGreater(mask.sum().item(), 0)

    def test_models_and_certified_smoothing(self):
        model = RobustCode2Vec(vocab_size=100, path_vocab_size=100, embedding_dim=32, max_contexts=16)
        ctx = torch.randint(1, 50, (4, 16, 3))
        mask = torch.ones((4, 16))
        logits, emb = model(ctx, mask=mask)
        self.assertEqual(logits.shape, (4, 2))
        self.assertEqual(emb.shape, (4, 32))

        gauss_cert = CertifiedDefenseCode2Vec(model, noise_scale=0.1)
        preds, conf = gauss_cert(ctx, mask=mask, num_samples=10)
        self.assertEqual(preds.shape, (4,))
        self.assertEqual(conf.shape, (4,))

        path_cert = PathAblationCertifiedCode2Vec(model, keep_prob=0.5, alpha=0.05)
        p_preds, p_conf, p_radii = path_cert(ctx, mask=mask, num_samples=20)
        self.assertEqual(p_preds.shape, (4,))
        self.assertEqual(p_radii.shape, (4,))

        attn_def = AttentionBoundedCode2Vec(model, max_attn_weight=0.15)
        a_logits, _ = attn_def(ctx, mask=mask)
        self.assertEqual(a_logits.shape, (4, 2))

    def test_gradient_attacks_no_autograd_errors(self):
        data = build_datasets(num_samples=40, max_contexts=32, seed=7)
        vocab = data["vocab"]
        loader = make_loader(data["train"], batch_size=8, shuffle=False)
        model = RobustCode2Vec(
            vocab_size=vocab.token_vocab_size,
            path_vocab_size=vocab.path_vocab_size,
            embedding_dim=32,
            max_contexts=32,
        )
        ctx, mask, labels, _ = next(iter(loader))

        for atk in [
            FGSMAttack(model, epsilon=0.1),
            PGDAttack(model, epsilon=0.1, steps=3),
            CWAttack(model, c=1.0, steps=5),
        ]:
            adv_emb = atk.attack(ctx, labels, mask=mask)
            self.assertEqual(adv_emb.shape, (ctx.size(0), 32))

        uap = UniversalAdversarialPerturbation(model, epsilon=0.1, steps=2).compute_uap(loader)
        self.assertEqual(uap.shape, (32,))

    def test_semantic_transformations_preserve_semantics_and_syntax(self):
        renamed = rename_identifiers(self.sample_code, {"records": "items", "total": "acc"})
        ast.parse(renamed)
        ns_orig, ns_ren = {}, {}
        exec(self.sample_code, ns_orig)
        exec(renamed, ns_ren)
        self.assertEqual(ns_orig["add_items"]([1, 2, 3], 2), ns_ren["add_items"]([1, 2, 3], 2))

        # Test opaque predicate injection preserves runtime behavior
        injected = inject_dead_code(self.sample_code, "unused = 999", use_opaque_predicate=True)
        ast.parse(injected)
        ns_inj = {}
        exec(injected, ns_inj)
        self.assertEqual(ns_orig["add_items"]([1, 2, 3], 2), ns_inj["add_items"]([1, 2, 3], 2))

        # Static DeadCodeSanitizer removes `if False:` but is bypassed by opaque predicate
        trivial_dead = inject_dead_code(self.sample_code, "unused = 999", use_opaque_predicate=False)
        sanitized = DeadCodeSanitizer.sanitize(trivial_dead)
        self.assertNotIn("unused", sanitized)
        sanitized_opaque = DeadCodeSanitizer.sanitize(injected)
        self.assertIn("unused", sanitized_opaque)


if __name__ == "__main__":
    unittest.main()
