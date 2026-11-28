---
title: "Latin: CPU speed"
weight: 2
---
Same 20 000-token LASLA test sample, after warm-up; tokens per second (accuracy on that sample in brackets):

| Model | 1 thread | 8 threads |
|---|---|---|
| lasla-plus (pie) | 484 (0.972 / 0.961) | 1 438 |
| lasla lemma-only (pie) | 656 (0.972) | 1 762 |
| best architecture (pie-thunder) | 511 (0.970 / 0.964) | 1 449 |
| best architecture, INT8 | 798 | 2 109 |
| T5 setup (pie-thunder) | 25 (0.949 / 0.796) | 67 |

The T5 setup is slow because every word is its own ≈100-byte prompt and its decoder has no key/value cache. Timings were taken on a shared machine; read the ratios. See [CPU inference]({{< relref "../inference" >}}) for INT8 and ONNX.
