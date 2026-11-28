---
title: "Ancient and Byzantine Greek"
weight: 4
---
Lemma and POS (Universal Dependencies UPOS) for Ancient and Byzantine Greek, trained on a unified dataset of about one million tokens (LXX, AGDT, Pedalion, UD PROIEL, UD Perseus, Gregori, Gorman, PapyGreek and others) with the lemmas aligned to the LSJ headwords. The recipe is the one used for the other languages: copy decoder, byte input, NFKC, Ranger (lr 1e-3), capitalisation noise and rare-lemma up-sampling.

**How to read the tables.** *Ours* = models trained with pie-thunder (one network for lemma and POS). *Theirs* = models published by others, run unchanged. Every table says which test file the numbers come from. Numbers from other people's papers are listed separately and are **not comparable** with ours, because their test sets differ.

**Data.** `train` has 1 009 927 tokens and `test` 60 528. The **gold** files (`train-lsj`, `test-lsj`) keep only the sentences whose lemmas are all LSJ headwords: 761 749 training tokens and **43 036 test tokens**. The per-period sets (classical, koine, late antique, Byzantine, papyri, poetry) come in both forms. All the numbers below are single runs.

## 1. The gold test file: ours against theirs
The same 43 036 tokens, scored as exact matches of the lemma after NFKC normalisation.

| Model | Whose | Lemma | POS |
|---|---|---|---|
| `gold` variant (published) | ours | 94.42 | 92.35 |
| `full` variant (published) | ours | 94.28 | 92.01 |
| main model with Ikelos candidate features (not published) | ours | 94.67 | 92.43 |
| gold stage on top of it (not published) | ours | **94.77** | **92.68** |
| soter-mini (`Zual/soter-mini`, 1.9 M parameters) | theirs | 93.01 | not predicted |
| Ikelos, most frequent training reading | theirs, plus a prior from our training set | 83.17 | not predicted |
| Ikelos, upper bound (the right reading if it is among its candidates) | theirs | 85.13 | not predicted |

Without punctuation (38 712 tokens), soter-mini scores 92.56 and Ikelos 92.46 (prior) and 94.64 (upper bound). The ranking is the same. Our own scores without punctuation have not been computed.

- **Conventions differ.** soter-mini follows the Perseus/AGDT lemma conventions, ours follow LSJ. Most of its misses are of the kind *τίς* against our *τις*, *εἶπον* against *λέγω* for *εἶπεν*, and *ἐγώ* against *ἡμεῖς* for *ἡμῶν*. With accents and case ignored it reaches 94.73, so part of the gap is the convention and not the model.
- **Possible overlap.** soter-mini was trained on UD Greek treebanks, which also feed our dataset, and we did not check how much of our test file it has seen.
- **Our scores** come from the training framework, which compares NFKC-normalised labels. On the other languages it agrees with the shared scoring script to within 0.1 point.

Ikelos is a rule-based analyzer (a port of Morpheus). It lists readings and does not choose one, so it is shown as a lexical baseline: the upper bound tells how often the right lemma is among its candidates, and the prior picks the reading most often chosen in our training data. It analyses about 129 forms per second on one thread.

## 2. Ours only, by period
Lemma / POS on the gold test files:

| Test set | `full` | `gold` | main + Ikelos | gold + Ikelos |
|---|---|---|---|---|
| whole gold test | 94.28 / 92.01 | 94.42 / 92.35 | 94.67 / 92.43 | **94.77 / 92.68** |
| classical | 95.25 / 92.52 | 95.38 / 92.81 | 95.60 / 92.77 | **95.74 / 93.31** |
| koine | 95.98 / 95.45 | 96.16 / 95.73 | 96.23 / 95.61 | **96.30** / 95.69 |
| Byzantine | 92.71 / 88.43 | 93.01 / 88.62 | 93.52 / 88.97 | **93.82 / 88.97** |
| papyri | 92.19 / 91.62 | 92.58 / 92.29 | 92.29 / 92.67 | **92.58 / 93.30** |
| poetry | 91.59 / 89.83 | 91.48 / 90.30 | 92.02 / 90.58 | **92.02 / 91.24** |

On the full test set (60 528 tokens, not restricted to LSJ headwords): `full` 94.40 / 91.71, `gold` 94.47 / 91.59, main + Ikelos 94.76 / 92.06, gold + Ikelos 94.74 / 91.86.

- **Ikelos features help:** about +0.4 lemma and +0.4 POS over the model without them, and every period improves. The features are the native Ikelos labels (noun, verb, participle, and the class of each indeclinable word) and a hashed bag of its lemmas, added to the word and character vectors (see [candidate features]({{< relref "candidates" >}})).
- **The gold stage adds little** once Ikelos is in (+0.1 on the gold test) and nothing on the full test.
- **Single runs:** differences of 0.1 to 0.2 point are within the noise.
- The Ikelos models are not published: they need the `ikelos` package at run time.

## 3. Figures from other papers (not comparable)
The soter-mini card reports 97.41 on UD PROIEL, 92.75 on UD Perseus and 98.59 on UD PTNK, on the official UD test sets. Our test sets are different, so these figures cannot be set beside ours.
