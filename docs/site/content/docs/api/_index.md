---
title: "API reference"
weight: 10
---
Reference for the Python API, the configuration options and the command line, generated from the source. Pages: [Model]({{< relref "model" >}}) · [Embeddings and encoders]({{< relref "embeddings" >}}) · [Decoders]({{< relref "decoders" >}}) · [Data]({{< relref "data" >}}) · [Candidate features]({{< relref "lexicon" >}}) · [Pretraining and benchmarking]({{< relref "pretrain" >}}) · [Configuration]({{< relref "config" >}}) · [Command line]({{< relref "cli" >}}).

## Short examples

Candidate sources (see [Candidate features]({{< relref "../candidates" >}})):
```python
from piethunder.lexicon import CandidateFeatures, build_source

src = build_source({"name": "dictionary", "path": "train.tsv"})   # form -> lemma/POS readings
src.candidates("manja")                                           # [Candidate(lemma=..., pos=...)]
feats = CandidateFeatures([src], emb_dim=256, inject=["emb"])
feats.featurize([["lo", "gat", "manja"]]).shape                   # (3 words, feature_dim)
```

The tiny T5 encoder as a standalone module:
```python
import torch
from piethunder.layers.soter import SoterEmbedding

enc = SoterEmbedding(soter_init="scratch", output_dim=256)
emb, outs, src_lengths = enc([["lo", "gat", "manja"]], torch.tensor([3]))
```

INT8 quantization of a loaded model: `PieThunder.load_from_checkpoint(...).eval().quantize()`.
