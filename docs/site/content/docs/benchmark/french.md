---
title: "Old and Middle French"
weight: 3
---
Lemma and POS (Pie tagset) for Old French (OF3C, the corpus of the École des chartes {{< cite "camps2021" >}}) and Middle French (the `mf-corpus`, 1300–1532), with the architecture and training recipe used for Greek: copy decoder, byte input, NFKC, Ranger, capitalisation noise and rare-lemma upsampling.

**Data.** Old French: the split built by the corpus tooling (1.16 M training tokens) and its NCA test sample. Middle French: the three annotated sub-corpora pooled (about 116 k tokens), cut into sentences at strong punctuation, with **whole texts** assigned to train (96.6 k tokens), dev (6.7 k) and test (12.0 k): the sub-corpora hold different excerpts of the same texts, so a split by file would leak. The two corpora share their conventions: 95 % of the Middle French lemma tokens occur in the Old French lemma vocabulary and 99.8 % of its POS tags are in the Old French tagset.

{{< results file="french" >}}

**Against the published model.** On the NCA out-of-domain sample, {{< cite "duval2022" >}} report 91.11 % lemma and 94.74 % POS for the École des chartes' Old French model; ours scores 93.44 % and 94.52 %, i.e. +2.3 on lemma and level on POS. The comparison is indicative, not exact: their count is 35 888 units against 34 136 tokens here (the corpus tooling drops some tokens), and their model was evaluated before the latest texts were added to OF3C, so part of the gap may come from more training data. Only 2 % of the test file's 8-word windows occur in our training split, so it is not leaked. The paper's own hyperparameters for the lemma model (2 character layers, embedding 300, hidden 150) are being tried in the same joint lemma-and-POS setting.

**Reading it.** Starting Middle French from the Old French model (vocabulary-aware transfer, lr 3e-4) beats training it from scratch by 3.8 points of lemma accuracy and 1.5 of POS; without any adaptation the Old French model is already close to the from-scratch model on lemma. Adapting costs 1.8 points of lemma accuracy on Old French (POS does not drop). All figures are single runs on small test sets (the Middle French test has 12 k tokens), so differences below a point should not be over-read. The Old French test sample comes from a different distribution than its dev split, which is why test accuracy (0.934) is below dev accuracy (0.977).

The Old French model is published as [`biblissima-textes/pie-thunder-french`](https://huggingface.co/biblissima-textes/pie-thunder-french) ([Publishing models]({{< relref "../publishing" >}})).
