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

## Several processes instead of many threads
These models are small, so extra threads inside one process help little (see the 1-thread and 8-thread columns above). Splitting the sentences over several **single-thread processes**, each with its own copy of the model, uses the cores much better:

```python
tagger = from_pretrained("<org>/<name>").quantize()
tagger.annotate(sentences, workers=8)           # fp32: the same output as workers=1
```
```bash
python -m piethunder.cli annotate --model <org>/<name> --input raw.txt --output tagged.tsv --workers 8 --quantize
```
Sentences are sorted by length and handed out in shards, so every process gets batches of similar lengths and the order of the result is unchanged. It needs a model loaded from an exported folder or a Hub repository (each process loads it once), and it is meant for CPU.

- **fp32:** the output is identical to a single process (the tests check it).
- **INT8:** dynamic quantization scales the activations of each batch, so a different batching, with workers or just another `batch_size`, can change a very small number of tokens (1 of 986 in a check on Latin). The accuracy is unchanged on average.
- **Scripts:** the worker processes are started fresh and import your script, so call `annotate(..., workers=N)` under `if __name__ == "__main__":`, as with any Python multiprocessing code.

## Finished words leave the decoder batch
The greedy lemma decoder stops feeding a word to the network as soon as it has produced its end-of-word symbol, and trims the source states to the longest word still running. Most lemmas are short, so later steps handle a few words instead of the whole batch. The output is identical to decoding the whole batch to the end (the tests compare the two).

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
