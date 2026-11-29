#!/usr/bin/env python
"""Configs for per-trait morphological heads on a FROZEN Latin lemma encoder.

The encoder (char BiRNN + sentence BiRNN) comes from a lemma-only checkpoint (`--init-from`); only new token-level
linear heads (one per trait, 1 or 2 layers) are trained (`model.freeze_encoder: true`, `init_from_mode: transfer`).
The lemma task is not part of the morph model: its decoder is irrelevant for the heads and the LASLA lemma column
differs from the one the encoder was trained on.

Data: LASLA `mood-tense-voice-pft-clitics-uppercase-enhanced` (header: token lemma pos Dis Gend Numb Case Deg
Mood_Tense_Voice Person); Mood_Tense_Voice is a single task.

    python scripts/latin/gen_latin_morph.py --init-from models/latin_lemma/<best>.ckpt --head linear|mlp
"""
import argparse
from pathlib import Path
import yaml

DATA = Path.home() / "dev" / "LASLA" / "mood-tense-voice-pft-clitics-uppercase-enhanced"
BASE = Path(__file__).resolve().parents[2] / "configs" / "seq" / "best_rnn_copy_byte.yaml"  # joint lemma+POS model's config (architecture, byte encoding)


def read_header(path):
    with open(path, encoding="utf-8") as f:
        return f.readline().rstrip("\n").split("\t")


def chars_missing(train_path, base_ckpt, limit=2_000_000):
    """Characters of the morph training data that the frozen encoder never saw (they would get a random,
    never-trained embedding row). Reported, not fatal."""
    import torch
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    known = set(ck["hyper_parameters"]["multilabelencoder"].char.table)
    seen = set()
    with open(train_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            seen.update(line.split("\t", 1)[0])
    return sorted(c for c in seen if c not in known)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", default=None, help="JOINT lemma+POS checkpoint (default config: models/seq/best_rnn_copy_byte): encoder and POS head are frozen")
    ap.add_argument("--head", required=True, choices=["linear", "mlp"])
    ap.add_argument("--hidden-size", type=int, default=256, help="mlp: hidden units")
    ap.add_argument("--head-dropout", type=float, default=0.1, help="mlp: dropout in the hidden layer")
    ap.add_argument("--data-root", default=str(DATA))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--optimizer", default="Adam", help="torch.optim or pytorch_optimizer name, e.g. Ranger")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-sent-len", type=int, default=120)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--accelerator", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--pos-input", action="store_true", help="feed the frozen POS head's softmax to every trait head")
    ap.add_argument("--with-embedding", action="store_true", help="also feed the context-free char-BiRNN word vector (the layer below the sentence encoder) to every trait head")
    ap.add_argument("--candidates", default=None, help="yaml with model.candidates (e.g. configs/candidates_collatinus.yaml) layered onto the model; use with the checkpoint that was trained with it")
    ap.add_argument("--joint", action="store_true", help="JOINT training: lemma + POS + all trait heads, nothing frozen (init-from optional: warm start)")
    ap.add_argument("--traits", nargs="+", default=None, help="train only these columns (default: all)")
    ap.add_argument("--out-dir", default="configs/latin")
    a = ap.parse_args()

    d = Path(a.data_root)
    header = read_header(d / "train.tsv")
    traits = [c for c in header[3:]]                 # Dis, Gend, ..., Mood_Tense_Voice, Person (pos is the frozen joint head)
    if a.traits:
        unknown = [t for t in a.traits if t not in traits]
        if unknown:
            raise SystemExit(f"unknown traits {unknown}; columns: {traits}")
        traits = list(a.traits)
    cols = {"pos": header.index("pos"), **{c: header.index(c) for c in traits}}

    if not a.joint and not a.init_from:
        raise SystemExit("--init-from is required unless --joint")
    cfg = yaml.safe_load(BASE.read_text())
    base_tasks = [dict(t) for t in cfg["tasks"] if t["name"] in ("lemma", "pos")]   # as in the joint base config
    name = "latin_morph_" + "_".join(traits if a.traits else ["all"]) + f"_{a.head}" + ("_posin" if a.pos_input else "") + ("_emb" if a.with_embedding else "") + ("_collatinus" if a.candidates else "") + ("" if a.optimizer == "Adam" else "_" + a.optimizer.lower())
    hidden = a.hidden_size if a.head == "mlp" else 0
    cfg["tasks"] = [{"name": t, "level": "token", "decoder": "linear", "context": "sentence", "layer": -1,
                     "hidden_size": hidden, "head_dropout": a.head_dropout if hidden else 0.0,
                     **({"inputs_from": ["pos"]} if a.pos_input else {}),
                     **({"with_embedding": True} if a.with_embedding else {})} for t in traits]
    if a.joint:
        # lemma + POS exactly as in the joint base config, all trainable, then the trait heads
        cfg["tasks"] = base_tasks + cfg["tasks"]
        cols = {"lemma": header.index("lemma"), **cols}
        name += "_joint" + ("" if a.init_from else "_scratch")
    else:
        cfg["tasks"].insert(0, {"name": "pos", "level": "token", "decoder": "linear", "context": "sentence",
                                "layer": -1, "frozen": True})
    cfg["data"].update(path_train=str(d / "train.tsv"), path_val=str(d / "dev.tsv"), path_test=str(d / "test.tsv"))
    cfg["data"]["dataset_params"] = {"all": {"max_sent_len": a.max_sent_len}}
    cfg["data"]["reader_params"]["all"]["header"] = True
    cfg["data"]["reader_params"]["all"]["tasks_columns"] = cols
    cfg["data"]["multilabelencoder"]["path"] = f"models/latin_morph/{name}/multilabelencoder.json"
    cfg["data"]["dataloader_hparams"]["all"]["num_workers"] = a.num_workers
    cfg["model"].update(include_lm=False)
    if a.candidates:
        cfg["model"]["candidates"] = yaml.safe_load(Path(a.candidates).read_text())["model"]["candidates"]
    if a.init_from:
        cfg["model"].update(init_from=a.init_from, init_from_mode="transfer")
    if not a.joint:
        cfg["model"]["freeze_encoder"] = True
    cfg["model"].pop("task_scheduler_config", None)
    cfg["model"]["task_scheduler_config"] = {"monitor": "loss", "factor": 1.0, "patience": 1000,
                                             "threshold": 0.0, "min_weight": 1.0}
    cfg["model"]["optimizer_config"] = {"name": a.optimizer, "lr": a.lr}
    monitor = f"val_{'Case' if 'Case' in traits else traits[0]}_accuracy_all"
    cfg["model"]["lr_scheduler_config"]["monitor"] = monitor
    tr = cfg["trainer"]
    tr.update(max_epochs=a.epochs, accelerator=a.accelerator, default_root_dir=f"models/latin_morph/{name}")
    if a.accelerator == "cpu":
        tr["precision"] = "32-true"
    for cb in tr["callbacks"]:
        ia = cb["init_args"]
        ia["monitor"] = monitor
        if "patience" in ia:
            ia["patience"] = a.patience
        if "dirpath" in ia:
            ia["dirpath"] = f"models/latin_morph/{name}/"
            ia["filename"] = name + "-{epoch:02d}-{" + monitor + ":.4f}"
    for lg in tr["logger"]:
        lg["init_args"]["name"] = f"latin_morph/{name}"

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(p)


if __name__ == "__main__":
    main()
