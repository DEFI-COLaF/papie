#!/usr/bin/env python
"""Morphology datasets for the "final" joint training (lemma + POS + one head per trait), Old then Middle French.

    python scripts/french/build_morph_data.py [--root ~/dev/fr-lemmatization-data] [--of3c ~/dev/OF3C/tooling]

Output: <root>/data/of3c_morph/{train,dev,test}.tsv and <root>/data/mf_morph/{train,dev,test}.tsv, all with the columns
    token lemma POS MODE TEMPS PERS NOMB GENRE CAS DEGRE
and values written as in OF3C (`MODE=ind`, `GENRE=x` = category does not apply), so the two stages share one tagset.

* Old French: the corpus' own morphology build (`output-morph`, 486k training tokens; train/dev) and the NCA sample for
  test (35.8k tokens). The constant SPEC column is dropped.
* Middle French: the glued `key=value|key=value` string of mf-corpus is split into the same columns; keys that are absent
  become `KEY=x`; `MORPH=empty` means no category applies. Splits are the existing whole-text splits of build_data.py.
"""
import argparse
from pathlib import Path

COLS = ["MODE", "TEMPS", "PERS.", "NOMB.", "GENRE", "CAS", "DEGRE"]       # header names are written without the dots
HEADER = ["token", "lemma", "POS", "MODE", "TEMPS", "PERS", "NOMB", "GENRE", "CAS", "DEGRE"]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        f.write("\t".join(HEADER) + "\n")
        for r in rows:
            f.write("" if r is None else "\t".join(r))
            f.write("\n")


def of3c_rows(path, drop_morph_col=False):
    with open(path, encoding="utf8") as f:
        head = f.readline().rstrip("\n").split("\t")
        idx = [head.index(c.rstrip(".")) for c in ["token", "lemma", "POS"] + COLS] if drop_morph_col else None
        for line in f:
            line = line.rstrip("\n")
            if not line:
                yield None
                continue
            p = line.split("\t")
            if idx:
                yield [p[i] for i in idx]
            else:
                yield p[:3] + [p[head.index(c.rstrip("."))] for c in COLS]


def mf_rows(path):
    with open(path, encoding="utf8") as f:
        f.readline()
        for line in f:
            line = line.rstrip("\n")
            if not line:
                yield None
                continue
            p = line.split("\t")
            kv = {}
            for item in (p[3] if len(p) > 3 else "").split("|"):
                item = item.strip()
                if "=" in item:
                    k, v = item.split("=", 1)
                    kv[k.strip()] = v.strip()
            yield p[:3] + [f"{c}={kv.get(c, 'x')}" for c in COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "dev" / "fr-lemmatization-data"))
    ap.add_argument("--of3c", default=str(Path.home() / "dev" / "OF3C" / "tooling"))
    a = ap.parse_args()
    root, of3c = Path(a.root), Path(a.of3c)
    out = root / "data" / "of3c_morph"
    write(out / "train.tsv", of3c_rows(of3c / "output-morph" / "train.tsv"))
    write(out / "dev.tsv", of3c_rows(of3c / "output-morph" / "dev.tsv"))
    write(out / "test.tsv", of3c_rows(of3c / "output-test" / "nca-sample-naomicorr.tsv", drop_morph_col=True))
    for split in ("train", "dev", "test"):
        write(root / "data" / "mf_morph" / f"{split}.tsv", mf_rows(root / "data" / "mf" / f"{split}.tsv"))
    for d in ("of3c_morph", "mf_morph"):
        for split in ("train", "dev", "test"):
            n = sum(1 for _ in open(root / "data" / d / f"{split}.tsv", encoding="utf8"))
            print(d, split, n, "lines")


if __name__ == "__main__":
    main()
