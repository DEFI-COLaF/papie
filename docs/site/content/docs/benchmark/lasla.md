---
title: "Latin: LASLA comparison"
weight: 1
---
*Ours* = models trained with PaPie 1.x. *Theirs* = the lasla-plus model {{< cite "lasla_models" >}} (PaPie < 1.0.0, École des chartes), trained on LASLA data with glued enclitics and `NOMcom`/`VER`-style tags. Models are compared **on the data and tagset they were trained on**: scoring lasla-plus on a variant with split clitics and different tags gives a misleading 0.916 lemma accuracy. **Models are only compared when run on the same test file with the same scoring script.**

## 1. Shared test file: ours against theirs
LASLA test file of the lasla-plus data (169 819 tokens). Both sides were trained on the train part of the same data. One scoring script for all rows: the same tokens, sentences cut at 35 tokens, lemma and POS as exact matches after NFKC normalisation.

| Model | Whose | Parameters | Lemma | POS |
|---|---|---|---|---|
| `pie-thunder-latin`, variant `base` (copy decoder, byte input) | ours | 8.9 M, lemma + POS | 97.14 | 96.61 |
| `pie-thunder-latin`, variant `collatinus` (with Collatinus candidate features) | ours | 8.9 M, lemma + POS | **97.27** | **96.77** |
| lasla-plus | theirs | 21.6 M, 9 tasks including morphology | 97.20 | 96.11 |

Lemma accuracy is a tie (the three are within 0.15 points); our models are 0.5 to 0.7 points ahead on POS. One run each, no significance test. Our models predict lemma and POS only; lasla-plus also predicts morphology.

## 2. Ours only
Scored by the training framework on the same file (NFKC-normalised labels; within 0.1 point of the table above):

| Model | Lemma | POS |
|---|---|---|
| best benchmark architecture, retrained | 97.18 | 96.66 |
| + Collatinus candidate features | 97.30 | 96.83 |
| T5 setup (frozen distilled encoder, T5 decoder, linear POS head) | 94.64 | 80.27 |

The T5 setup trails by 2.6 points of lemma and 16 of POS ([T5 evaluation]({{< relref "../t5/evaluation" >}})).

## Data hygiene: a corpus that is partly in the training data
The gold corpus of non-classical Latin by {{< cite "glaise2021" >}} is meant as a robustness *test* for models trained on classical Latin. Matching 8-word windows shows that **about 42 % of its tokens (19 of its 39 texts, each 87–100 % covered) also appear in the lasla-plus training data** used above, including Augustine's *De civitate Dei*, Hilary's *Tractatus super psalmos*, Bede and Gregory of Tours. The other 20 texts, among them More's *Utopia* and the *Legenda aurea* excerpts, do not. The earlier `latin/` split has no such overlap, and the dev and test sets of either variant have none. For a model trained on the lasla-plus data, only the uncovered texts are a fair held-out test.
