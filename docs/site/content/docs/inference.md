---
title: "CPU inference"
weight: 8
---
## INT8 quantization
`PieThunder.quantize()` converts LSTM/GRU/Linear layers to dynamic INT8 after loading — no retraining. Measured on two Latin models — the best benchmark architecture (copy decoder, byte input) and lasla-plus — on 20 000 test tokens (the effect comes from the layer types, not the language):

| Model | Variant | 1 thread | 8 threads | Lemma | POS |
|---|---|---|---|---|---|
| copy decoder (pie-thunder) | fp32 | 514 tok/s | 1 377 tok/s | 0.9700 | 0.9635 |
| | **int8** | **798** (1.55×) | **2 109** (1.53×) | 0.9696 | 0.9639 |
| lasla-plus (pie) | fp32 | 484 tok/s | 1 438 tok/s | 0.9718 | 0.9606 |
| | **int8** | **745** (1.54×) | **2 088** (1.45×) | 0.9717 | 0.9604 |

About **1.5× faster with no measurable accuracy change** (differences of ±0.0004 are noise at this sample size). Most of the gain comes from the decoder, whose per-step linear layers dominate.

## Where the time goes
Profiling the copy-decoder model, **66 %** of CPU time is the autoregressive lemma decoder loop (many tiny steps) and 34 % the embedding, sentence encoder and POS head.

{{< diagram "profile" >}}

## ONNX
Exporting the character and sentence BiRNN blocks to ONNX works and is numerically identical (max difference 1e-7), but **ONNX Runtime was not faster** than PyTorch's own CPU kernels for them (LSTM 28 vs 30 ms, GRU 30 vs 15 ms on a 600-word batch; ORT's INT8 LSTM no better). The remaining 66 % is a data-dependent decoding loop that does not export without a rewrite. ONNX is therefore **not recommended** for these models; INT8 quantization is.

## Benchmark your own model
```bash
python -m piethunder.cli cpu-benchmark -c config.yaml --ckpt best.ckpt \
    --tokens 20000 --threads 1,8 --variants fp32,int8
```
```
   variant |    threads |      tok/s |   speed-up |  lemma acc |    pos acc
      fp32 |          1 |        514 |      1.00x |     0.9700 |     0.9635
      int8 |          1 |        798 |      1.55x |     0.9696 |     0.9639
```
It samples the test file once, warms up, and reports tokens per second (decoding only) and per-task exact-match accuracy for every variant and thread count; `--json out.json` saves the rows. Timings are noisy on a busy machine — compare the ratios.
