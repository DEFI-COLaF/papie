#!/usr/bin/env python3
"""Convert a CoNLL-U file to the TSV format pie-thunder's TSVReader expects.

pie-thunder reads ``.tsv`` only (one token per line, blank line between
sentences, an optional header). This writes columns ``form<TAB>lemma<TAB>pos``
(POS = UPOS, column 4 of CoNLL-U), skipping comments (``#``), multi-word-token
ranges (id ``10-11``) and empty nodes (id ``8.1``).

Usage::

    python -m piethunder.scripts.conllu_to_tsv in.conllu out.tsv
    python -m piethunder.scripts.conllu_to_tsv in.conllu out.tsv --pos-col 5  # XPOS
"""

import argparse


def conllu_to_tsv(in_path, out_path, lemma_col=2, pos_col=3, header=True):
    n_sents = n_toks = 0
    with open(in_path, encoding="utf-8") as fin, \
            open(out_path, "w", encoding="utf-8") as fout:
        if header:
            fout.write("form\tlemma\tpos\n")
        pending = False  # whether the current sentence has emitted any token
        for line in fin:
            line = line.rstrip("\n")
            if line.startswith("#"):
                continue
            if not line.strip():
                if pending:
                    fout.write("\n")  # sentence separator
                    n_sents += 1
                    pending = False
                continue
            fields = line.split("\t")
            tok_id = fields[0]
            if "-" in tok_id or "." in tok_id:
                # multi-word-token range or empty node -> skip
                continue
            form = fields[1]
            lemma = fields[lemma_col] if len(fields) > lemma_col else "_"
            pos = fields[pos_col] if len(fields) > pos_col else "_"
            # guard against empty/underscore lemma (fall back to the form)
            if lemma in ("", "_"):
                lemma = form
            fout.write(f"{form}\t{lemma}\t{pos}\n")
            n_toks += 1
            pending = True
        if pending:
            fout.write("\n")
            n_sents += 1
    print(f"{in_path} -> {out_path}: {n_sents} sentences, {n_toks} tokens")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conllu")
    ap.add_argument("tsv")
    ap.add_argument("--lemma-col", type=int, default=2, help="0-based CoNLL-U column for lemma (default 2)")
    ap.add_argument("--pos-col", type=int, default=3, help="0-based CoNLL-U column for POS (default 3 = UPOS)")
    ap.add_argument("--no-header", action="store_true")
    args = ap.parse_args()
    conllu_to_tsv(args.conllu, args.tsv, args.lemma_col, args.pos_col,
                  header=not args.no_header)


if __name__ == "__main__":
    main()
