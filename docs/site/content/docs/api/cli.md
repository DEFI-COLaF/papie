---
title: "Command line"
weight: 8
---
All commands run as `python -m piethunder.cli <command>` (or `piethunder <command>` once installed).

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

| Command | What it does |
|---|---|
| `fit`, `validate`, `test`, `predict` | the Lightning CLI; configured by YAML, several `-c` files merge |
| `distill-embeddings` | distil the small T5 encoder (`-c config --set key=value …`) |
| `fit-silver` | pretrain on silver data for a set number of epochs, then fine-tune on gold |
| `annotate` | label raw text with a trained model to create silver data |
| `cpu-benchmark` | CPU speed and accuracy, fp32 vs INT8 |

`python -m piethunder.lexicon.precompute` is a separate module.

### `piethunder.cli fit-silver`

```text
usage: piethunder fit-silver [-h] -c CONFIG --silver SILVER --silver-epochs
                             SILVER_EPOCHS [--workdir WORKDIR] [--force]
                             [--dry-run]

``fit-silver`` — train for a *manual number of epochs on silver data*
(automatically annotated, noisier, usually much larger), then fine-tune on the
gold data with the usual early stopping::

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        config(s) for `fit` on the GOLD data
  --silver SILVER       silver TSV (same columns/format as the gold);
                        repeatable
  --silver-epochs SILVER_EPOCHS
                        epochs to train on silver before gold
  --workdir WORKDIR     stage configs, label encoder and the silver checkpoint
                        (default: runs/silver/<config name>)
  --force               redo the silver stage even if its checkpoint exists
  --dry-run             write the stage configs and print the plan only
```

### `piethunder.cli annotate`

```text
usage: piethunder annotate [-h] -c CONFIG --ckpt CKPT --input INPUT --output
                           OUTPUT [--max-sent-len MAX_SENT_LEN]
                           [--batch-size BATCH_SIZE] [--device DEVICE]

python -m piethunder.cli fit-silver -c config.yaml --silver silver.tsv
--silver-epochs 5

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
  --ckpt CKPT           trained model (the annotator / teacher)
  --input INPUT         raw text or a TSV with tokens in column 0
  --output OUTPUT
  --max-sent-len MAX_SENT_LEN
                        longer sentences are split
  --batch-size BATCH_SIZE
  --device DEVICE       cpu | cuda
```

### `piethunder.cli cpu-benchmark`

```text
usage: piethunder cpu-benchmark [-h] -c CONFIG --ckpt CKPT [--test TEST]
                                [--tokens TOKENS]
                                [--max-sent-len MAX_SENT_LEN]
                                [--threads THREADS] [--variants VARIANTS]
                                [--batch-size BATCH_SIZE] [--seed SEED]
                                [--json JSON]

``piethunder cpu-benchmark``: CPU inference speed and accuracy of a trained
checkpoint, with and without dynamic INT8 quantization, at one or several
thread counts.

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        training config(s), as for `fit`
  --ckpt CKPT
  --test TEST           TSV to sample from (default: data.path_test of the
                        config)
  --tokens TOKENS
  --max-sent-len MAX_SENT_LEN
  --threads THREADS     comma-separated, e.g. 1,8
  --variants VARIANTS   comma-separated: fp32,int8
  --batch-size BATCH_SIZE
  --seed SEED
  --json JSON           also write the results to this file
```

### `piethunder.lexicon.precompute`

```text
usage: precompute.py [-h] -c CONFIG [--split {train,dev,test}] [--no-save]

options:
  -h, --help            show this help message and exit
  -c CONFIG, --config CONFIG
                        repeatable; later files override earlier ones (as the
                        Lightning CLI does)
  --split {train,dev,test}
  --no-save
```
