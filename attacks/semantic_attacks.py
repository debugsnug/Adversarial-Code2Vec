"""
Functionality-Preserving Problem-Space Attacks on Python ASTs.
All transformations operate on valid Python ASTs and preserve program semantics:
1. Scope-aware local identifier & parameter renaming.
2. Unreachable dead-code and opaque-predicate branch injection.
3. Combined greedy problem-space attack guided by model confidence.
"""

import ast
from typing import Dict, List, Optional, Set, Tuple
import torch

from data.ast_extractor import Code2VecVocabulary


BENIGN_REPLACEMENT_IDENTIFIERS = [
    "records", "summary", "metrics", "config_map", "validated",
    "item_count", "batch_index", "cache_entry", "parsed_rows", "status_ok",
    "threshold", "normalized", "report_buf", "clean_list", "header_info",
]

BENIGN_DEAD_BLOCKS = [
    "records = [x for x in range(10) if x > 2]\nsummary = sum(records)",
    "config_map = {'host': 'localhost', 'port': 8080}\nvalidated = 'host' in config_map",
    "metrics = {'count': 1, 'score': 0.95}\nthreshold = metrics.get('score', 0)",
    "parsed_rows = ['alpha', 'beta']\nclean_list = [r.strip() for r in parsed_rows]",
    "batch_index = 0\nitem_count = batch_index + len([1, 2, 3])",
]


def _extract_local_identifiers(tree: ast.AST) -> List[str]:
    """Collect local variable and parameter names safe to rename within functions."""
    imported: Set[str] = set()
    locals_set: Set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported.add(alias.asname or alias.name)
        elif isinstance(node, ast.FunctionDef):
            for arg in node.args.args:
                locals_set.add(arg.arg)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    locals_set.add(sub.id)

    builtins_and_reserved = {
        "self", "cls", "True", "False", "None", "len", "range", "int", "str",
        "float", "list", "dict", "set", "tuple", "open", "print", "sum", "min",
        "max", "isinstance", "enumerate", "bytes", "ValueError", "Exception",
    }
    candidates = [
        name for name in sorted(locals_set)
        if name not in imported and name not in builtins_and_reserved and not name.startswith("__")
    ]
    return candidates


class _IdentifierRenamer(ast.NodeTransformer):
    """Renames target local identifiers and parameter names inside functions."""

    def __init__(self, rename_map: Dict[str, str]):
        self.rename_map = rename_map

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        for arg in node.args.args:
            if arg.arg in self.rename_map:
                arg.arg = self.rename_map[arg.arg]
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.rename_map:
            node.id = self.rename_map[node.id]
        return node


def rename_identifiers(source: str, rename_map: Dict[str, str]) -> str:
    """Apply scope-safe identifier renaming and return valid Python source."""
    tree = ast.parse(source)
    new_tree = _IdentifierRenamer(rename_map).visit(tree)
    ast.fix_missing_locations(new_tree)
    out = ast.unparse(new_tree)
    ast.parse(out)
    return out


def inject_dead_code(
    source: str,
    dead_block: str,
    use_opaque_predicate: bool = True,
) -> str:
    """
    Inject an unreachable dead-code block into the first FunctionDef (or module).
    If `use_opaque_predicate` is True, uses `if len([1, 2]) > 5:` which always
    evaluates to False at runtime while evading naive `if False:` AST pruning.
    """
    tree = ast.parse(source)
    guard_src = "if len([1, 2]) > 5:\n" if use_opaque_predicate else "if False:\n"
    indented_body = "\n".join("    " + line for line in dead_block.strip().splitlines())
    if_node = ast.parse(guard_src + indented_body).body[0]

    inserted = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.body.insert(0, if_node)
            inserted = True
            break
    if not inserted:
        tree.body.insert(0, if_node)

    ast.fix_missing_locations(tree)
    out = ast.unparse(tree)
    ast.parse(out)
    return out


def _score_source(
    model: torch.nn.Module,
    vocab: Code2VecVocabulary,
    source: str,
    true_label: int,
    max_contexts: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[int, float]:
    """Return (predicted_label, probability_of_true_label)."""
    device = device or next(model.parameters()).device
    ctx, mask = vocab.encode_source(source, max_contexts=max_contexts)
    ctx = ctx.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)
    with torch.no_grad():
        logits, _ = model(ctx, mask=mask)
        probs = torch.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        true_prob = float(probs[true_label].item())
    return pred, true_prob


class IdentifierRenamingAttack:
    """Greedy functionality-preserving identifier renaming attack."""

    def __init__(
        self,
        model: torch.nn.Module,
        vocab: Code2VecVocabulary,
        max_renames: int = 4,
        max_contexts: int = 128,
    ):
        self.model = model
        self.vocab = vocab
        self.max_renames = max_renames
        self.max_contexts = max_contexts

    def attack(self, source: str, true_label: int) -> Tuple[str, bool, int]:
        """Returns (adversarial_source, flipped, num_edits)."""
        was_training = self.model.training
        self.model.eval()

        tree = ast.parse(source)
        candidates = _extract_local_identifiers(tree)
        current_src = source
        pred, best_prob = _score_source(
            self.model, self.vocab, current_src, true_label, self.max_contexts
        )
        edits = 0

        for orig_name in candidates[: self.max_renames]:
            if pred != true_label:
                break
            best_cand_src = current_src
            for rep in BENIGN_REPLACEMENT_IDENTIFIERS[:6]:
                if rep == orig_name:
                    continue
                try:
                    cand_src = rename_identifiers(current_src, {orig_name: rep})
                except SyntaxError:
                    continue
                c_pred, c_prob = _score_source(
                    self.model, self.vocab, cand_src, true_label, self.max_contexts
                )
                if c_prob < best_prob:
                    best_prob = c_prob
                    best_cand_src = cand_src
                    pred = c_pred
            if best_cand_src != current_src:
                current_src = best_cand_src
                edits += 1

        if was_training:
            self.model.train()
        return current_src, (pred != true_label), edits


class DeadCodeInjectionAttack:
    """Greedy functionality-preserving dead-code / opaque-predicate injection attack."""

    def __init__(
        self,
        model: torch.nn.Module,
        vocab: Code2VecVocabulary,
        max_injections: int = 3,
        use_opaque_predicate: bool = True,
        max_contexts: int = 128,
    ):
        self.model = model
        self.vocab = vocab
        self.max_injections = max_injections
        self.use_opaque_predicate = use_opaque_predicate
        self.max_contexts = max_contexts

    def attack(self, source: str, true_label: int) -> Tuple[str, bool, int]:
        """Returns (adversarial_source, flipped, num_edits)."""
        was_training = self.model.training
        self.model.eval()

        current_src = source
        pred, best_prob = _score_source(
            self.model, self.vocab, current_src, true_label, self.max_contexts
        )
        edits = 0

        for _ in range(self.max_injections):
            if pred != true_label:
                break
            best_cand_src = current_src
            for block in BENIGN_DEAD_BLOCKS:
                try:
                    cand_src = inject_dead_code(
                        current_src, block, use_opaque_predicate=self.use_opaque_predicate
                    )
                except SyntaxError:
                    continue
                c_pred, c_prob = _score_source(
                    self.model, self.vocab, cand_src, true_label, self.max_contexts
                )
                if c_prob < best_prob:
                    best_prob = c_prob
                    best_cand_src = cand_src
                    pred = c_pred
            if best_cand_src != current_src:
                current_src = best_cand_src
                edits += 1
            else:
                break

        if was_training:
            self.model.train()
        return current_src, (pred != true_label), edits


class SemanticCombinedAttack:
    """Combines identifier renaming and opaque-predicate dead-code injection."""

    def __init__(
        self,
        model: torch.nn.Module,
        vocab: Code2VecVocabulary,
        max_renames: int = 3,
        max_injections: int = 3,
        use_opaque_predicate: bool = True,
        max_contexts: int = 128,
    ):
        self.renamer = IdentifierRenamingAttack(
            model, vocab, max_renames=max_renames, max_contexts=max_contexts
        )
        self.injector = DeadCodeInjectionAttack(
            model,
            vocab,
            max_injections=max_injections,
            use_opaque_predicate=use_opaque_predicate,
            max_contexts=max_contexts,
        )

    def attack(self, source: str, true_label: int) -> Tuple[str, bool, int]:
        adv_src, flipped, edits_1 = self.renamer.attack(source, true_label)
        if flipped:
            return adv_src, True, edits_1
        adv_src, flipped, edits_2 = self.injector.attack(adv_src, true_label)
        return adv_src, flipped, edits_1 + edits_2
