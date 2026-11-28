"""``piethunder cpu-benchmark``: CPU inference speed and accuracy of a trained checkpoint,
with and without dynamic INT8 quantization, at one or several thread counts.

    python -m piethunder.cli cpu-benchmark -c config.yaml --ckpt best.ckpt \
        [--test test.tsv] [--tokens 20000] [--threads 1,8] [--variants fp32,int8]

The same random sample of the test file (sentences chunked to ``--max-sent-len`` words) is run
through every (variant, threads) pair after a warm-up batch; tokens per second covers
``model.predict`` (free-running decoding) only. Accuracy is exact match per task against the
gold columns named in the config. Compare ratios, not absolute values, on a busy machine.
"""
import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import torch
import yaml


def _read_sentences(path, header=True):
    sent = []
    with open(path, encoding="utf8") as f:
        if header:
            next(f, None)
        for line in f:
            line = line.rstrip("\n")
            if line:
                sent.append(line.split("\t"))
            elif sent:
                yield sent
                sent = []
    if sent:
        yield sent


def sample_test_file(test_path, out_path, tokens=20000, max_sent_len=35, seed=0, header=True):
    """Write a random sample (about ``tokens`` tokens) of ``test_path`` to ``out_path``; returns
    the sentences as lists of TSV fields."""
    chunks = []
    for s in _read_sentences(test_path, header):
        chunks += [s[i:i + max_sent_len] for i in range(0, len(s), max_sent_len)]
    random.Random(seed).shuffle(chunks)
    out, n = [], 0
    for c in chunks:
        if n >= tokens:
            break
        out.append(c)
        n += len(c)
    with open(out_path, "w", encoding="utf8") as f:
        if header:
            f.write(open(test_path, encoding="utf8").readline())
        for c in out:
            f.write("\n".join("\t".join(t) for t in c) + "\n\n")
    return out


def _build(config_paths, sample_path, batch_size, ckpt):
    from piethunder.cli import PieCLI
    from piethunder.model import PieThunder
    from piethunder.data.dataset.datamodule import PieDataModule
    override = Path(tempfile.mkdtemp()) / "override.yaml"
    override.write_text(yaml.safe_dump({
        "data": {"path_test": str(sample_path),
                 "dataloader_hparams": {"all": {"batch_size": batch_size, "num_workers": 0}}},
        "trainer": {"accelerator": "cpu", "precision": "32-true", "logger": False, "callbacks": []}}))
    args = [x for c in config_paths for x in ("-c", c)] + ["-c", str(override)]
    cli = PieCLI(PieThunder, PieDataModule, run=False, save_config_callback=None, args=args)
    cli.datamodule.setup("test")
    batches = list(cli.datamodule.test_dataloader())

    def load():
        model = PieThunder.load_from_checkpoint(
            ckpt, map_location="cpu", weights_only=False,
            tasks_dict=cli.datamodule.tasks_dict, multilabelencoder=cli.datamodule.multilabelencoder)
        return model.eval()
    return load, batches


def _predict(model, batch, tasks):
    inp = {k: batch[k] for k in ("word_ids", "word_lengths", "char_ids", "char_lengths", "raw_words")}
    with torch.inference_mode():
        return model.model.predict(inp, tasks, return_probs=False, use_lm=False)


def run_variant(load, batches, tasks, variant, threads):
    torch.set_num_threads(threads)
    model = load()
    if variant == "int8":
        model.quantize()
    elif variant != "fp32":
        raise ValueError(f"unknown variant {variant!r} (fp32|int8)")
    _predict(model, batches[0], tasks)  # warm-up
    preds = {t: [] for t in tasks}
    t0 = time.perf_counter()
    for b in batches:
        p = _predict(model, b, tasks)
        for t in tasks:
            if model.tasks[t].level == "char":
                preds[t].extend(p[t])                       # flat: one string per word
            else:
                preds[t].extend(x for s in p[t] for x in s)  # per sentence -> flat
    return time.perf_counter() - t0, preds


def format_table(rows, tasks):
    head = ["variant", "threads", "tok/s", "speed-up", *[f"{t} acc" for t in tasks]]
    lines = [" | ".join(f"{h:>10}" for h in head), "-+-".join("-" * 10 for _ in head)]
    for r in rows:
        cells = [r["variant"], str(r["threads"]), f"{r['tok_s']:.0f}", f"{r['speedup']:.2f}x",
                 *[f"{r['acc'][t]:.4f}" for t in tasks]]
        lines.append(" | ".join(f"{c:>10}" for c in cells))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="piethunder cpu-benchmark", description=__doc__.split("\n\n")[0])
    ap.add_argument("-c", "--config", action="append", required=True, help="training config(s), as for `fit`")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", default=None, help="TSV to sample from (default: data.path_test of the config)")
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--max-sent-len", type=int, default=35)
    ap.add_argument("--threads", default="1", help="comma-separated, e.g. 1,8")
    ap.add_argument("--variants", default="fp32,int8", help="comma-separated: fp32,int8")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="also write the results to this file")
    a = ap.parse_args(argv)

    cfg = {}
    for p in a.config:
        for k, v in yaml.safe_load(open(p)).items():
            cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    data = cfg["data"]
    reader = data["reader_params"]["all"]
    header = reader.get("header", True)
    cols = reader["tasks_columns"]
    test = a.test or data["path_test"]
    sample = Path(tempfile.mkdtemp()) / "sample.tsv"
    sents = sample_test_file(test, sample, a.tokens, a.max_sent_len, a.seed, header)
    gold = {t: [tok[c] for s in sents for tok in s] for t, c in cols.items()}
    n = len(gold[next(iter(gold))])
    load, batches = _build(a.config, sample, a.batch_size, a.ckpt)
    tasks = [t for t in gold if t != "lm"]

    rows, base = [], {}
    for threads in [int(x) for x in a.threads.split(",")]:
        for variant in a.variants.split(","):
            secs, preds = run_variant(load, batches, tasks, variant, threads)
            acc = {t: sum(p == g for p, g in zip(preds[t], gold[t])) / n for t in tasks}
            tok_s = n / secs
            base.setdefault(threads, tok_s)
            rows.append({"variant": variant, "threads": threads, "tok_s": tok_s,
                         "speedup": tok_s / base[threads], "acc": acc, "tokens": n})
            print(f"  done {variant} @ {threads} threads: {tok_s:.0f} tok/s", flush=True)
    print(f"\n{n} tokens from {test}\n")
    print(format_table(rows, tasks))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    main()
