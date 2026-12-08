"""Silver-data pretraining followed by gold fine-tuning, and silver-data creation.

``fit-silver`` — train for a *manual number of epochs on silver data* (automatically annotated,
noisier, usually much larger), then fine-tune on the gold data with the usual early stopping::

    python -m papie.cli fit-silver -c config.yaml --silver silver.tsv --silver-epochs 5

``annotate`` — produce a silver TSV by running a trained model over raw text::

    python -m papie.cli annotate -c config.yaml --ckpt teacher.ckpt --input raw.txt --output silver.tsv

Both stages run through the ordinary ``fit`` command, so every config option applies unchanged.
"""
import argparse
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import yaml


def deep_merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_merge(a[k], v)
        else:
            a[k] = deepcopy(v)
    return a


def load_config(paths):
    cfg = {}
    for p in paths:
        deep_merge(cfg, yaml.safe_load(open(p)))
    return cfg


def _cb_name(cb):
    return cb.get("class_path", "").rsplit(".", 1)[-1]


def plan_silver(cfg, silver_path, silver_epochs, workdir, vocab_path=None):
    """Build the two stage configs. Pure function (no I/O) so it can be inspected and tested.

    Stage A trains on ``silver_path`` for exactly ``silver_epochs`` epochs: early stopping is dropped
    and the only checkpoint kept is ``last.ckpt`` in ``<workdir>/silver_ckpt``. Stage B is the original
    config on the gold data, warm-started from that checkpoint (``model.init_from``). Both stages use one
    label encoder, built from gold + silver so that neither vocabulary is truncated.
    """
    if silver_epochs < 1:
        raise ValueError("--silver-epochs must be >= 1")
    workdir = Path(workdir)
    mle = str(workdir / "multilabelencoder.json")
    ckpt_dir = workdir / "silver_ckpt"

    a = deepcopy(cfg)
    a["data"]["path_train"] = str(silver_path)
    a["data"]["multilabelencoder"]["path"] = mle
    tr = a.setdefault("trainer", {})
    tr["max_epochs"] = silver_epochs
    cbs = [c for c in tr.get("callbacks", []) if _cb_name(c) not in ("EarlyStopping", "ModelCheckpoint")]
    cbs.append({"class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
                "init_args": {"dirpath": str(ckpt_dir), "save_last": True, "save_top_k": 0,
                              "every_n_epochs": 1}})
    tr["callbacks"] = cbs
    for lg in tr.get("logger", []) or []:
        ia = lg.get("init_args", {})
        if "name" in ia:
            ia["name"] = f"{ia['name']}_silver"

    b = deepcopy(cfg)
    b["data"]["multilabelencoder"]["path"] = mle
    b.setdefault("model", {})["init_from"] = str(ckpt_dir / "last.ckpt")
    return a, b


def _concat_tsv(out_path, paths, header=True):
    """Concatenate TSV files into ``out_path`` keeping a single header; returns the number of rows."""
    n = 0
    with open(out_path, "w", encoding="utf8") as out:
        for i, p in enumerate(paths):
            with open(p, encoding="utf8") as f:
                first = next(f, None)
                if first is None:
                    continue
                if header and i == 0:
                    out.write(first)
                elif not header:
                    out.write(first)
                    n += bool(first.strip())
                for line in f:
                    out.write(line)
                    n += bool(line.strip())
    return n


def _run(cmd, log=None):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        raise SystemExit(f"stage failed ({r.returncode}): {' '.join(cmd)}")


def fit_silver(argv=None):
    ap = argparse.ArgumentParser(prog="papie fit-silver", description=__doc__.split("\n\n")[1])
    ap.add_argument("-c", "--config", action="append", required=True, help="config(s) for `fit` on the GOLD data")
    ap.add_argument("--silver", action="append", required=True, help="silver TSV (same columns/format as the gold); repeatable")
    ap.add_argument("--silver-epochs", type=int, required=True, help="epochs to train on silver before gold")
    ap.add_argument("--workdir", default=None, help="stage configs, label encoder and the silver checkpoint (default: runs/silver/<config name>)")
    ap.add_argument("--force", action="store_true", help="redo the silver stage even if its checkpoint exists")
    ap.add_argument("--dry-run", action="store_true", help="write the stage configs and print the plan only")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    reader = cfg["data"]["reader_params"]["all"]
    header = reader.get("header", True)
    work = Path(a.workdir or Path("runs/silver") / Path(a.config[-1]).stem)
    work.mkdir(parents=True, exist_ok=True)

    silver = work / "silver.tsv"
    n = _concat_tsv(silver, a.silver, header)
    vocab = work / "vocab_train.tsv"
    _concat_tsv(vocab, [cfg["data"]["path_train"], silver], header)
    cfg_a, cfg_b = plan_silver(cfg, silver, a.silver_epochs, work)
    (work / "stage_a_silver.yaml").write_text(yaml.safe_dump(cfg_a, sort_keys=False))
    (work / "stage_b_gold.yaml").write_text(yaml.safe_dump(cfg_b, sort_keys=False))
    ckpt = work / "silver_ckpt" / "last.ckpt"
    print(f"silver: {n} rows from {len(a.silver)} file(s); {a.silver_epochs} epoch(s), then gold\n"
          f"workdir: {work}")
    if a.dry_run:
        return

    mle = Path(cfg_a["data"]["multilabelencoder"]["path"])
    if not mle.exists():  # label encoder over gold + silver (built once by instantiating the data module)
        from papie.cli import PieCLI
        from papie.model import PaPie
        from papie.data.dataset.datamodule import PieDataModule
        cfg_v = deepcopy(cfg_a)
        cfg_v["data"]["path_train"] = str(vocab)
        vp = work / "stage_vocab.yaml"
        vp.write_text(yaml.safe_dump(cfg_v, sort_keys=False))
        PieCLI(PaPie, PieDataModule, run=False, save_config_callback=None, args=["-c", str(vp)])
        print(f"label encoder written: {mle}")

    py = sys.executable
    if a.force or not ckpt.exists():
        _run([py, "-m", "papie.cli", "fit", "-c", str(work / "stage_a_silver.yaml")])
    else:
        print(f"silver stage skipped (found {ckpt}; --force to redo)")
    _run([py, "-m", "papie.cli", "fit", "-c", str(work / "stage_b_gold.yaml")])


# ---------------------------------------------------------------------------------------------
def read_raw(path, header=False):
    """Raw input -> list of token lists. A TSV (tabs in the first line, tokens in column 0, blank line
    between sentences) or plain text (one sentence per line, whitespace-separated tokens)."""
    lines = Path(path).read_text(encoding="utf8").split("\n")
    if header:
        lines = lines[1:]
    sents = []
    if any("\t" in l for l in lines[:20]):
        cur = []
        for l in lines:
            if l.strip():
                cur.append(l.split("\t")[0])
            elif cur:
                sents.append(cur)
                cur = []
        if cur:
            sents.append(cur)
    else:
        sents = [l.split() for l in lines if l.strip()]
    return sents


def format_silver(sents, preds, tasks_columns, header=True):
    """TSV text with every task at its configured column (other columns ``_``). ``preds[task]`` is a
    flat list of labels, sentence-major."""
    ncol = max(tasks_columns.values()) + 1
    names = ["token"] + [f"col{i}" for i in range(1, ncol)]
    for t, c in tasks_columns.items():
        names[c] = t
    out = ["\t".join(names)] if header else []
    k = 0
    for s in sents:
        for w in s:
            row = ["_"] * ncol
            row[0] = w
            for t, c in tasks_columns.items():
                row[c] = preds[t][k]
            out.append("\t".join(row))
            k += 1
        out.append("")
    return "\n".join(out) + "\n"


def annotate(argv=None):
    ap = argparse.ArgumentParser(prog="papie annotate", description=__doc__.split("\n\n")[2])
    ap.add_argument("-c", "--config", action="append", help="config of the annotator (with --ckpt)")
    ap.add_argument("--ckpt", help="trained Lightning checkpoint (the annotator / teacher)")
    ap.add_argument("--model", help="alternative to -c/--ckpt: an exported model folder or a Hub repo id")
    ap.add_argument("--revision", default=None, help="Hub revision (commit sha) for --model")
    ap.add_argument("--variant", default=None, help="variant of a multi-variant repository (default: its default)")
    ap.add_argument("--tasks", nargs="+", default=None, help="--model only: keep only these heads")
    ap.add_argument("--disable", nargs="+", default=None, help="--model only: switch these heads off")
    ap.add_argument("--max-lemma-len", type=int, default=None, help="--model only: longest lemma the decoder may write, in symbols (bytes for byte models)")
    ap.add_argument("--lexicon", default=None, help="--model only: 'module:function' form -> readings (lemma or (lemma, pos)); lemmas are restricted to its readings")
    ap.add_argument("--unknown", choices=["model", "form"], default="model", help="with --lexicon: lemma of a form the lexicon does not know")
    ap.add_argument("--input", required=True, help="raw text or a TSV with tokens in column 0")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-sent-len", type=int, default=35, help="longer sentences are split")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--workers", type=int, default=1,
                    help="--model only, CPU: that many single-thread processes (much faster than many threads in one)")
    ap.add_argument("--quantize", action="store_true", help="--model only, CPU: INT8 dynamic quantization (about 1.5x faster)")
    a = ap.parse_args(argv)

    import torch
    if a.model:                       # exported / Hub model: no config needed
        from papie.hub import from_pretrained
        tagger = from_pretrained(a.model, variant=a.variant, revision=a.revision, device=a.device,
                                 tasks=a.tasks, disable=a.disable,
                                 max_lemma_len=a.max_lemma_len, lexicon=a.lexicon, unknown=a.unknown)
        sents = [s[i:i + a.max_sent_len] for s in read_raw(a.input) for i in range(0, len(s), a.max_sent_len)]
        if a.quantize:
            tagger.quantize()
        rows = tagger.annotate(sents, batch_size=a.batch_size, workers=a.workers)
        cols = list(tagger.tasks)
        with open(a.output, "w", encoding="utf8") as f:
            f.write("\t".join(["token"] + cols) + "\n")
            for s in rows:
                f.write("\n".join("\t".join([d["token"]] + [d[t] for t in cols]) for d in s) + "\n\n")
        print(f"wrote {sum(map(len, sents))} tokens in {len(sents)} sentences to {a.output}")
        return
    if not (a.config and a.ckpt):
        raise SystemExit("give either --model, or both -c/--config and --ckpt")
    if a.workers > 1 or a.quantize:
        raise SystemExit("--workers / --quantize work with --model (an exported model); export the checkpoint first")
    from papie.benchmark import _build

    cfg = load_config(a.config)
    reader = cfg["data"]["reader_params"]["all"]
    cols = reader["tasks_columns"]
    ncol = max(cols.values()) + 1
    sents = [s[i:i + a.max_sent_len] for s in read_raw(a.input) for i in range(0, len(s), a.max_sent_len)]

    tmp = Path(tempfile.mkdtemp()) / "raw.tsv"  # dummy labels so the data module can read it
    with open(tmp, "w", encoding="utf8") as f:
        f.write("\t".join(["token"] + ["_"] * (ncol - 1)) + "\n")
        for s in sents:
            f.write("\n".join("\t".join([w] + ["_"] * (ncol - 1)) for w in s) + "\n\n")
    load, batches = _build(a.config, tmp, a.batch_size, a.ckpt)
    model = load().eval().to(a.device)
    tasks = [t for t in cols if t != "lm"]
    preds = {t: [] for t in tasks}
    for b in batches:
        b = model.transfer_batch_to_device(b, torch.device(a.device), 0)
        inp = {k: b[k] for k in ("word_ids", "word_lengths", "char_ids", "char_lengths", "raw_words")}
        with torch.inference_mode():
            p = model.model.predict(inp, tasks, return_probs=False, use_lm=False)
        for t in tasks:
            preds[t].extend(p[t] if model.tasks[t].level == "char" else [x for s in p[t] for x in s])
    Path(a.output).write_text(format_silver(sents, preds, {t: cols[t] for t in tasks}, reader.get("header", True)),
                              encoding="utf8")
    print(f"wrote {sum(map(len, sents))} tokens in {len(sents)} sentences to {a.output}")


if __name__ == "__main__":
    fit_silver()
