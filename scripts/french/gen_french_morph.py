#!/usr/bin/env python
"""Configs for the "final" joint morphology training of the French models: lemma + POS + one linear head per trait,
nothing frozen, warm-started (transfer) from the previous model. Same recipe as the Latin joint run.

    python scripts/french/build_morph_data.py
    python scripts/french/gen_french_morph.py --stage old    --init-from models/french/of3c_copy_byte/<best>.ckpt
    python scripts/french/gen_french_morph.py --stage middle --init-from models/french/of3c_morph/<best>.ckpt

old     OF3C morphology build (+ NCA sample as test), from the Old French lemma+POS model (lr 5e-4).
middle  mf-corpus morphology, fine-tuned from the Old French morph model (lr 3e-4 like mf_ft), whole-text test split.
"""
import argparse
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = Path.home() / "dev" / "fr-lemmatization-data" / "data"
TRAITS = ["MODE", "TEMPS", "PERS", "NOMB", "GENRE", "CAS", "DEGRE"]
STAGES = {"old": ("of3c_morph", 5e-4), "middle": ("mf_morph", 3e-4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--monitor", default="val_CAS_accuracy_all")
    ap.add_argument("--suffix", default="", help="appended to the run name (e.g. _direct) so outputs do not overwrite another run")
    ap.add_argument("--out-dir", default="configs/french")
    a = ap.parse_args()
    name, lr = STAGES[a.stage]
    name += a.suffix
    data_name = STAGES[a.stage][0]
    cfg = yaml.safe_load((ROOT / "configs" / "french" / "mf_ft.yaml").read_text())     # same stack as of3c_copy_byte
    cfg["tasks"] += [{"name": t, "level": "token", "decoder": "linear", "context": "sentence", "layer": -1} for t in TRAITS]
    d = DATA / data_name
    cfg["data"].update(path_train=str(d / "train.tsv"), path_val=str(d / "dev.tsv"), path_test=str(d / "test.tsv"))
    cols = {"lemma": 1, "pos": 2}
    cols.update({t: 3 + i for i, t in enumerate(TRAITS)})
    cfg["data"]["reader_params"]["all"]["tasks_columns"] = cols
    cfg["data"]["multilabelencoder"]["path"] = f"models/french/{name}/multilabelencoder.json"
    cfg["model"].update(init_from=a.init_from, init_from_mode="transfer")
    cfg["model"]["optimizer_config"]["lr"] = lr
    cfg["model"]["lr_scheduler_config"]["monitor"] = a.monitor
    tr = cfg["trainer"]
    tr.update(max_epochs=a.epochs, default_root_dir=f"models/french/{name}")
    for cb in tr["callbacks"]:
        ia = cb["init_args"]
        ia["monitor"] = a.monitor
        if "patience" in ia:
            ia["patience"] = a.patience
        if "dirpath" in ia:
            ia["dirpath"] = f"models/french/{name}/"
            ia["filename"] = name + "-{epoch:02d}-{" + a.monitor + ":.4f}"
    for lg in tr["logger"]:
        lg["init_args"]["name"] = f"french/{name}"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(out / f"{name}.yaml")


if __name__ == "__main__":
    main()
