"""
AST Path-Context Extractor for Python code (Code2Vec representation).
Extracts (start_token, ast_path, end_token) triples from Python ASTs
without external native compiler dependencies.
"""

import ast
import hashlib
import random
from collections import Counter
from typing import Dict, List, Optional, Tuple
import torch


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def _node_label(node: ast.AST) -> str:
    """Return a concise structural label for an AST node."""
    return type(node).__name__


def _leaf_token(node: ast.AST) -> Optional[str]:
    """Extract a normalized token string if node is a leaf of interest."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            val = node.value.strip().replace("\n", " ")
            if len(val) > 24:
                val = val[:24]
            return f"STR:{val}" if val else "STR:EMPTY"
        if isinstance(node.value, (int, float)):
            return f"NUM:{node.value}"
        if isinstance(node.value, bool):
            return f"BOOL:{node.value}"
        if node.value is None:
            return "NONE"
    if isinstance(node, ast.arg):
        return node.arg
    if isinstance(node, ast.FunctionDef):
        return node.name
    if isinstance(node, ast.alias):
        return node.name
    return None


def _collect_leaves_with_paths(
    root: ast.AST,
) -> List[Tuple[str, List[str]]]:
    """
    Traverse AST and return list of (token, root_to_node_path) for each leaf.
    """
    leaves: List[Tuple[str, List[str]]] = []

    def dfs(node: ast.AST, current_path: List[str]) -> None:
        label = _node_label(node)
        next_path = current_path + [label]
        tok = _leaf_token(node)
        children = list(ast.iter_child_nodes(node))
        if tok is not None and (not children or isinstance(node, (ast.Name, ast.Constant, ast.arg, ast.alias))):
            leaves.append((tok, next_path))
        elif tok is not None and isinstance(node, ast.Attribute):
            leaves.append((tok, next_path))
        for child in children:
            dfs(child, next_path)

    dfs(root, [])
    return leaves


def extract_path_contexts(
    source: str,
    max_contexts: int = 128,
    max_path_len: int = 8,
    max_leaves: int = 40,
    seed: Optional[int] = None,
) -> List[Tuple[str, str, str]]:
    """
    Extract Code2Vec (start_token, path, end_token) triples from Python source.

    Returns an empty list if syntax is invalid.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    leaves = _collect_leaves_with_paths(tree)
    if len(leaves) < 2:
        if len(leaves) == 1:
            tok, p = leaves[0]
            return [(tok, "|".join(p[-max_path_len:]), tok)]
        return []

    if len(leaves) > max_leaves:
        leaves = leaves[:max_leaves]

    contexts: List[Tuple[str, str, str]] = []
    n = len(leaves)
    for i in range(n):
        tok_i, path_i = leaves[i]
        for j in range(i + 1, n):
            tok_j, path_j = leaves[j]
            # Find lowest common ancestor prefix length
            lca = 0
            limit = min(len(path_i), len(path_j))
            while lca < limit and path_i[lca] == path_j[lca]:
                lca += 1
            up_len = len(path_i) - lca
            down_len = len(path_j) - lca
            if up_len + down_len + 1 > max_path_len:
                continue
            up_part = list(reversed(path_i[lca:]))
            lca_node = [path_i[lca - 1]] if lca > 0 else ["Module"]
            down_part = path_j[lca:]
            path_str = "^".join(up_part) + "|" + lca_node[0] + "|" + "v".join(down_part)
            contexts.append((tok_i, path_str, tok_j))

    if len(contexts) > max_contexts:
        rng = random.Random(seed) if seed is not None else random.Random(
            int(hashlib.md5(source.encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
        )
        contexts = rng.sample(contexts, max_contexts)

    return contexts


class Code2VecVocabulary:
    """Vocabulary mapping tokens and AST paths to integer IDs."""

    def __init__(self, max_token_vocab: int = 10000, max_path_vocab: int = 10000):
        self.max_token_vocab = max_token_vocab
        self.max_path_vocab = max_path_vocab
        self.token2idx: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.path2idx: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2token: Dict[int, str] = {0: PAD_TOKEN, 1: UNK_TOKEN}
        self.idx2path: Dict[int, str] = {0: PAD_TOKEN, 1: UNK_TOKEN}

    def fit(self, all_contexts: List[List[Tuple[str, str, str]]]) -> "Code2VecVocabulary":
        token_counts: Counter = Counter()
        path_counts: Counter = Counter()
        for ctx_list in all_contexts:
            for start_tok, path_str, end_tok in ctx_list:
                token_counts[start_tok] += 1
                token_counts[end_tok] += 1
                path_counts[path_str] += 1

        for tok, _ in token_counts.most_common(self.max_token_vocab - 2):
            if tok not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[tok] = idx
                self.idx2token[idx] = tok

        for p, _ in path_counts.most_common(self.max_path_vocab - 2):
            if p not in self.path2idx:
                idx = len(self.path2idx)
                self.path2idx[p] = idx
                self.idx2path[idx] = p

        return self

    def encode_source(
        self,
        source: str,
        max_contexts: int = 128,
        max_path_len: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a Python source string into:
            contexts_tensor: (max_contexts, 3) LongTensor
            mask_tensor: (max_contexts,) FloatTensor (1.0 for valid, 0.0 for pad)
        """
        raw_contexts = extract_path_contexts(
            source, max_contexts=max_contexts, max_path_len=max_path_len
        )
        return self.encode_contexts(raw_contexts, max_contexts=max_contexts)

    def encode_contexts(
        self,
        raw_contexts: List[Tuple[str, str, str]],
        max_contexts: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tensor = torch.zeros((max_contexts, 3), dtype=torch.long)
        mask = torch.zeros((max_contexts,), dtype=torch.float32)

        for i, (s_tok, p_str, e_tok) in enumerate(raw_contexts[:max_contexts]):
            tensor[i, 0] = self.token2idx.get(s_tok, 1)
            tensor[i, 1] = self.path2idx.get(p_str, 1)
            tensor[i, 2] = self.token2idx.get(e_tok, 1)
            mask[i] = 1.0

        return tensor, mask

    @property
    def token_vocab_size(self) -> int:
        return len(self.token2idx)

    @property
    def path_vocab_size(self) -> int:
        return len(self.path2idx)
