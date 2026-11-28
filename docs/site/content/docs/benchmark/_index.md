---
title: "Benchmarks"
weight: 10
---
Results are reported per language; Latin is the first. A 128-trial cross-architecture search on Latin, dev lemma accuracy:

| Architecture | Best |
|---|---|
| copy decoder | **0.9693** |
| attentional | 0.9685 |
| masked decoder | 0.9636 |
| frozen ByT5 + attentional | 0.9629 |
| frozen ByT5 + masked | 0.9289 |

Character versus byte input and Ranger versus Adam make no difference; the ceiling is ≈0.97. The winner — copy decoder, byte input, Ranger lr 1e-3, 2×200 character encoder, one 384-unit sentence BiRNN — is the *best architecture* below.

- [LASLA comparison]({{< relref "lasla" >}}) · [CPU speed]({{< relref "cpu" >}}) · [Old and Middle French]({{< relref "french" >}})

Greek and Occitan will be added.
