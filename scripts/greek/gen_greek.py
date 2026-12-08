#!/usr/bin/env python
"""Greek lemmatizer + POS config: the best benchmark architecture (copy decoder, byte input, Ranger lr 1e-3,
2x200 char encoder, one 384-unit sentence BiRNN) with NFKC normalisation, capitalisation noise and rare-lemma
up-sampling. Prints the config path.

    python scripts/greek/gen_greek.py [--data-dir DIR] [--name greek_copy_byte_nfkc] [--no-noise] [--no-sampling]
"""
import argparse, importlib.util
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gen_bench", HERE.parent / "hpsearch" / "gen_bench.py")
gb = importlib.util.module_from_spec(spec); spec.loader.exec_module(gb)

DATA = "/home/tclerice/dev/greek-new-lemmatization-data/data/lemmatizer"

IKELOS_CACHE = "runs/candidates/ikelos_greek.json"


def ikelos_vocab(cache_path):
    """Feature vocabulary = the native Ikelos labels ("noun", "verb", "indeclinable article", ...) seen in the analysis cache."""
    import json
    if not Path(cache_path).exists():
        return None
    cache = json.load(open(cache_path, encoding="utf8"))
    return sorted({c[1] for cands in cache.values() for c in cands if c[1]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--name", default=None, help="default: greek_copy_byte_nfkc[_ikelos], and <that>_gold for --stage gold")
    ap.add_argument("--allow-missing-cache", action="store_true",
                    help="ikelos: write the config even if the analysis cache does not exist yet (used to build the cache)")
    ap.add_argument("--candidates", choices=["none", "ikelos"], default="none",
                    help="ikelos: add the Ikelos candidate features (model.candidates); run names get an _ikelos suffix")
    ap.add_argument("--stage", choices=["main", "gold"], default="main",
                    help="gold: final fine-tuning on the LSJ-resolved gold set (train-lsj/dev-lsj/test-lsj)")
    ap.add_argument("--init-from", default=None, help="gold: checkpoint of the main model (exact warm start)")
    ap.add_argument("--mle", default=None, help="gold: label encoder of the main model (shared)")
    ap.add_argument("--ft-lr", type=float, default=3e-4, help="gold: learning rate")
    ap.add_argument("--normalization", default="NFKC", choices=["NFC", "NFD", "NFKC", "NFKD"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--max-sent-len", type=int, default=120, help="longer sentences are cut into chunks")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--no-sampling", action="store_true")
    ap.add_argument("--out-dir", default="configs/greek")
    a = ap.parse_args()
    gold = a.stage == "gold"
    base = "greek_copy_byte_nfkc" + ("_ikelos" if a.candidates == "ikelos" else "")
    a.name = a.name or (base + "_gold" if gold else base)
    sfx = "-lsj" if gold else ""

    cfg = yaml.safe_load(Path(gb.BASES["nomask"]).read_text())
    cfg["seed_everything"] = 1
    arch = next(x for x in gb.ARCHS if x["name"] == "copy")
    lt = gb.lemma_task(cfg); lt.update(arch["lemma"])
    lt.update(utfnorm=True, utfnorm_type=a.normalization)
    lt["max_lemma_len"] = 48    # decoding steps: byte-encoded Greek is 2 bytes a letter; 1.6 % of the lemmas exceed 20 bytes (longest: 36)
    gb.apply_encoding(cfg, lt, "byte")
    combo = {"lr": a.ft_lr if gold else 1e-3, "optimizer": "Ranger", "dropout": 0.25, "cemb_dim": 200,
             "cemb_layers": 2, "sent_hidden_size": 384, "sent_layers": 1}
    for k, v in combo.items():
        gb.set_nested(cfg, gb.LOCATIONS[k], v)

    d = a.data_dir.rstrip("/")
    cfg["data"].update(path_train=f"{d}/train{sfx}.tsv", path_val=f"{d}/dev{sfx}.tsv", path_test=f"{d}/test{sfx}.tsv")
    cfg["data"]["dataset_params"] = {"all": {"max_sent_len": a.max_sent_len}}
    cfg["tasks"].append({"name": "pos", "level": "token", "decoder": "linear", "context": "sentence", "layer": -1})
    cfg["data"]["reader_params"]["all"]["tasks_columns"] = {"lemma": 1, "pos": 2}
    me = cfg["data"]["multilabelencoder"]
    me.update(utfnorm=True, utfnorm_type=a.normalization,
              path=a.mle if (gold and a.mle) else f"models/greek/{a.name}/multilabelencoder.json")
    if not a.no_noise:  # capitalisation noise on the training input only
        cfg["data"]["noise"] = {"uppercase": {"ratio": 0.05},
                                "titlecase": {"ratio": 0.10, "word_ratio": 0.30}}
    if not a.no_sampling:  # rare-lemma up-sampling
        cfg["data"]["sampling"] = {"task": "lemma", "method": "power", "alpha": 0.5, "reference_count": 50,
                                   "aggregate": "max", "max_weight": 10}
    if gold:
        if not (a.init_from and a.mle):
            raise SystemExit("--stage gold needs --init-from CKPT and --mle LABEL_ENCODER.json (of the main model)")
        cfg["model"].update(init_from=a.init_from, init_from_mode="exact")
    if a.candidates == "ikelos":
        vocab = ikelos_vocab(IKELOS_CACHE)
        if vocab is None and not a.allow_missing_cache:
            raise SystemExit(f"{IKELOS_CACHE} is missing: run the analysis first (python -m papie.lexicon.precompute -c <config>)")
        cfg["model"]["candidates"] = {      # native Ikelos labels as features, no mapping onto UD tags
            "inject": ["emb", "outs"], "pos_vocab": vocab, "lemma_hash_dim": 64, "dropout": 0.2,
            "sources": [{"name": "ikelos", "cache_path": IKELOS_CACHE}]}
    gb.set_run_controls(cfg, a.epochs, a.patience, a.num_workers)  # gpu, bf16-mixed, patience
    cfg["trainer"]["default_root_dir"] = f"models/greek/{a.name}"
    for cb in cfg["trainer"].get("callbacks", []):
        ia = cb.get("init_args", {})
        if "dirpath" in ia: ia["dirpath"] = f"models/greek/{a.name}/"
        if "filename" in ia: ia["filename"] = f"{a.name}-{{epoch:02d}}-{{val_lemma_accuracy_all:.4f}}"
    for lg in cfg["trainer"].get("logger", []):
        lg.get("init_args", {})["name"] = f"greek/{a.name}"
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    p = out / f"{a.name}.yaml"; p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)); print(p)


if __name__ == "__main__":
    main()
