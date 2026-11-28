---
title: "Latin: LASLA comparison"
weight: 1
---
The lasla-plus model {{< cite "lasla_models" >}} was trained on LASLA data with glued enclitics and `NOMcom`/`VER`-style tags. Models must be compared **on the data and tagset they were trained on**: scoring it on a variant with split clitics and different tags gives a misleading 0.916 lemma accuracy. All numbers below use its own data.

{{< results file="lasla" >}}

- The classic architecture **matches lasla-plus on lemma** (−0.02) and is **0.55 points better on POS** (one seed; sentence chunking differs slightly between scorers).
- The T5 setup trails by 2.6 points on lemma and 16 on POS.

## Data hygiene: a corpus that is partly in the training data
The gold corpus of non-classical Latin by {{< cite "glaise2021" >}} is meant as a robustness *test* for models trained on classical Latin. Matching 8-word windows shows that **about 42 % of its tokens (19 of its 39 texts, each 87–100 % covered) also appear in the lasla-plus training data** used above, including Augustine's *De civitate Dei*, Hilary's *Tractatus super psalmos*, Bede and Gregory of Tours. The other 20 texts, among them More's *Utopia* and the *Legenda aurea* excerpts, do not. The earlier `latin/` split has no such overlap, and the dev and test sets of either variant have none. For a model trained on the lasla-plus data, only the uncovered texts are a fair held-out test.
