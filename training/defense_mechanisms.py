"""
Additional defense mechanisms for Code2Vec:
1. DeadCodeSanitizer: Static AST pre-processing that strips unreachable `if False:`
   branches (demonstrating both static sanitization and its limitation against
   adaptive opaque-predicate attacks).
2. AttentionEntropyRegularizer: Encourages distributed attention across AST paths.
"""

import ast
import torch


class _DeadIfFalseStripper(ast.NodeTransformer):
    """Removes `if False:` blocks (without `orelse`) from Python ASTs."""

    def visit_If(self, node: ast.If):
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and node.test.value is False:
            if node.orelse:
                return node.orelse
            return None
        return node


class DeadCodeSanitizer:
    """Static AST sanitizer that removes trivial `if False:` dead branches."""

    @staticmethod
    def sanitize(source: str) -> str:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return source
        cleaned = _DeadIfFalseStripper().visit(tree)
        ast.fix_missing_locations(cleaned)
        return ast.unparse(cleaned)


def attention_entropy_loss(attn_weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Negative entropy penalty on attention weights to discourage over-reliance
    on a single AST path context (which makes models vulnerable to injection).
    Minimizing this loss maximizes attention entropy.
    """
    eps = 1e-8
    valid = attn_weights * mask
    entropy = -(valid * torch.log(valid + eps)).sum(dim=1)
    return -entropy.mean()
