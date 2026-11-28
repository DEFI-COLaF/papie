"""Precompute candidates for every form of a config's data, save the caches, and print an
*oracle* report (how often the gold lemma / POS is among the candidates).

    python -m piethunder.lexicon.precompute -c configs/x.yaml [--split dev] [--no-save]

Reads ``model.candidates.sources`` and the data paths / task columns from the
same config the model trains with; sources with a ``cache_path`` are persisted there.
"""
import argparse
from collections import Counter

import yaml

from piethunder.lexicon.sources import CachedSource, build_source


def read_tsv(path, cols, header=True):
    rows = []
    with open(path, encoding="utf8") as f:
        if header:
            next(f, None)
        for line in f:
            line = line.rstrip("\n")
            if line:
                fs = line.split("\t")
                rows.append((fs[0], {k: fs[c] for k, c in cols.items()}))
    return rows


def deep_merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_merge(a[k], v)
        else:
            a[k] = v
    return a


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True,
                    help="repeatable; later files override earlier ones (as the Lightning CLI does)")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)
    cfg = {}
    for path in a.config:
        deep_merge(cfg, yaml.safe_load(open(path)))
    ccfg = cfg["model"].get("candidates") or cfg["model"].get("model_config", {}).get("candidates")
    if not ccfg:
        raise SystemExit("config has no model.candidates")
    data = cfg["data"]
    cols = data["reader_params"]["all"]["tasks_columns"]
    header = data["reader_params"]["all"].get("header", True)
    sources = [build_source(s) for s in ccfg["sources"]]
    paths = {"train": data["path_train"], "dev": data["path_val"], "test": data["path_test"]}
    splits = {k: read_tsv(v, cols, header) for k, v in paths.items() if v}
    forms = {w for rows in splits.values() for w, _ in rows}
    print(f"{len(forms)} distinct forms over {sum(map(len, splits.values()))} tokens")
    for k, src in enumerate(sources):
        for w in forms:
            src.candidates(w)
        if not a.no_save and isinstance(src, CachedSource) and src.cache_path:
            src.save()
        rows = splits[a.split]
        st = Counter()
        for w, gold in rows:
            cands = src.candidates(w)
            lem = {c.lemma for c in cands}
            pos = {c.pos for c in cands if c.pos}
            st["n"] += 1
            st["unknown"] += not cands
            st["ambiguous"] += len(lem) > 1 or len(pos) > 1
            st["cands"] += len(cands)
            if cands:
                st["lemma_hit"] += gold.get("lemma") in lem
                if "pos" in gold:
                    st["pos_hit"] += gold["pos"] in pos
                    st["pos_known"] += bool(pos)
        n, known = st["n"], max(st["n"] - st["unknown"], 1)
        print(f"\n[source {k}: {type(getattr(src, 'source', src)).__name__}] split={a.split} tokens={n}")
        print(f"  unknown forms      {st['unknown']/n:7.2%}")
        print(f"  ambiguous          {st['ambiguous']/n:7.2%}")
        print(f"  avg candidates     {st['cands']/n:7.2f}")
        print(f"  lemma in cands     {st['lemma_hit']/n:7.2%}  (of known: {st['lemma_hit']/known:.2%})")
        if "pos" in cols:
            print(f"  POS in cands       {st['pos_hit']/n:7.2%}  (of tokens with POS cands: "
                  f"{st['pos_hit']/max(st['pos_known'],1):.2%})")


if __name__ == "__main__":
    main()
