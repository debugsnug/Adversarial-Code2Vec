"""
Extracts function-level changed Python code pairs from CrossVul parquet shards
into data/dataset.jsonl. Only functions that actually changed between
vulnerable_code and fixed_code are included, eliminating identical boilerplate.
"""

import ast
import json
import warnings
from pathlib import Path
from typing import Dict, List
import pandas as pd


def _extract_functions(source: str) -> Dict[str, str]:
    """Return mapping of function_name -> unparsed function source."""
    funcs: Dict[str, str] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return funcs

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            try:
                body = ast.unparse(node)
                if len(body.splitlines()) >= 3:
                    funcs[node.name] = body
            except Exception:
                continue
    return funcs


def prepare_dataset() -> None:
    dfs = []
    for p in ["data/crossvul_0.parquet", "data/crossvul_1.parquet"]:
        if Path(p).exists():
            df = pd.read_parquet(p)
            dfs.append(df[df["language"] == "python"])

    if not dfs:
        raise FileNotFoundError("No CrossVul parquet shards found in data/")

    py_df = pd.concat(dfs, ignore_index=True)
    rows: List[dict] = []
    seen_hashes = set()

    for idx, row in py_df.iterrows():
        vul_funcs = _extract_functions(str(row["vulnerable_code"]))
        fix_funcs = _extract_functions(str(row["fixed_code"]))
        common = set(vul_funcs.keys()) & set(fix_funcs.keys())

        for fname in common:
            v_src = vul_funcs[fname]
            f_src = fix_funcs[fname]
            if v_src == f_src:
                continue
            if v_src not in seen_hashes:
                seen_hashes.add(v_src)
                rows.append({"code": v_src, "label": 1, "cwe_id": str(row.get("cwe_id", "")), "pair_id": int(idx)})
            if f_src not in seen_hashes:
                seen_hashes.add(f_src)
                rows.append({"code": f_src, "label": 0, "cwe_id": str(row.get("cwe_id", "")), "pair_id": int(idx)})

    out_path = Path("data/dataset.jsonl")
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    n_vul = sum(1 for r in rows if r["label"] == 1)
    n_fix = sum(1 for r in rows if r["label"] == 0)
    print(f"Extracted {len(rows)} changed Python functions -> {out_path} (vulnerable: {n_vul}, fixed: {n_fix})")


if __name__ == "__main__":
    prepare_dataset()
