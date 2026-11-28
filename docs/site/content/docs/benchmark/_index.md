---
title: "Benchmarks"
weight: 10
---
Results are reported per language. **Every table says whose model each row is** — *ours* (trained with pie-thunder) or *theirs* (published by the École des chartes team, trained with Pie) — and **models are only compared when they were run on the same test file with the same scoring script.** Figures from papers or model pages, measured on other test sets, are listed apart as not comparable.

## Where we stand against the published models (shared test files)

| Language | Test file | Ours | Theirs | Lemma, ours vs theirs | POS, ours vs theirs |
|---|---|---|---|---|---|
| Latin | LASLA test, 169 819 tokens | `pie-thunder-latin` | lasla-plus | tie (97.14–97.27 vs 97.20) | ahead (96.61–96.77 vs 96.11) |
| Old French | NCA sample, 34 136 tokens | `pie-thunder-french`, `old` | Deucalion release 1.0.0 | slightly behind (93.37 vs 93.65) | slightly behind (94.44 vs 94.82) |
| Middle French | mf-corpus test split, 12 012 tokens (*seen in their training*) | `pie-thunder-french`, `middle` | Zenodo 2026 | ahead (92.25 vs 87.48) | behind (94.13 vs 94.93) |

Single runs on test sets of 12 k to 170 k tokens: differences under half a point are within noise. Details and caveats are on the language pages.

## Latin architecture search
A 128-trial cross-architecture search on Latin, dev lemma accuracy (our models only):

| Architecture | Best |
|---|---|
| copy decoder | **0.9693** |
| attentional | 0.9685 |
| masked decoder | 0.9636 |
| frozen ByT5 + attentional | 0.9629 |
| frozen ByT5 + masked | 0.9289 |

Character versus byte input and Ranger versus Adam make no difference; the ceiling is ≈0.97. The winner — copy decoder, byte input, Ranger lr 1e-3, 2×200 character encoder, one 384-unit sentence BiRNN — is the *best architecture* below.

- [LASLA comparison]({{< relref "lasla" >}}) · [CPU speed]({{< relref "cpu" >}}) · [Old and Middle French]({{< relref "french" >}})

Greek and Occitan will be added; the Greek page will include the rule-based Ikelos analyzer as a lexical baseline.
