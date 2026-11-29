---
title: "Latin: CPU speed"
weight: 2
---
Same fixed 20 000-token sample of the LASLA test file for every model, run after a warm-up; tokens per second, with accuracy on that sample in brackets (lemma / POS). *Ours* = PaPie 1.x models, *theirs* = the published PaPie < 1.0.0 models. All rows ran on the same machine, which was shared with training jobs, so read the ratios.

| Model | Whose | 1 thread | 8 threads |
|---|---|---|---|
| lasla-plus (lemma, POS and morphology) | theirs | 484 (0.972 / 0.961) | 1 438 |
| lasla lemma-only model | theirs | 656 (0.972) | 1 762 |
| best architecture (joint lemma + POS) | ours | 511 (0.970 / 0.964) | 1 449 |
| best architecture, INT8 quantization | ours | 798 | 2 109 |
| T5 setup | ours | 25 (0.949 / 0.796) | 67 |

The T5 setup is slow because every word is its own ≈100-byte prompt and its decoder has no key/value cache. Timings were taken on a shared machine; read the ratios. See [CPU inference]({{< relref "../inference" >}}) for INT8 and ONNX.
