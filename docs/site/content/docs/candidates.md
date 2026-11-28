---
title: "Candidate features"
weight: 5
---
A language-independent, opt-in input that tells the model the *possible* (lemma, POS) readings of each form, from a dictionary or an external analyzer. Off unless `model.candidates` is configured.

**Sources:** `dictionary` (TSV; works for any language), `collatinus` (Latin only; pycollatinus {{< cite "pycollatinus" "collatinus" >}}, needs a regex `tag_map` onto the dataset tagset), `callable` (`module:function`), or any `class_path`. Each is cached per form (`cache_path` persists it).

**Features** per word and source: POS multi-hot · counts (lemmas, POS, unknown, ambiguous) · optional hashed bag of lemma strings. `dropout` hides a word's candidates during training, so the model copes with missing or wrong analyses.

## Where it plugs into the network

{{< diagram "candidates_wiring" "The candidate path (dashed) joins the word encoding in the embedding module." >}}

The features are added **inside the embedding module**, right after the character encoder and before the sentence encoder. A linear layer maps them to each target's size, and the result is **added** to two tensors:

1. **`emb`, the word vector** (`inject: emb`). It then goes through the sentence encoder, so the information reaches (a) the POS/morphology heads, which read the sentence encoder's output, and (b) the lemma decoder's *context*, the per-word vector it receives at every decoding step. Without a sentence encoder (`use_sentence_encoder: false`) it feeds the heads and decoders directly.
2. **`outs`, the per-character (or per-byte) states of the word** (`inject: outs`, masked to the word's real length). These are what the lemma decoder **attends over** while it writes the lemma; with the T5 decoder they are the prompt states it cross-attends to.

Both linear layers start at **zero**, so at step 0 the network is exactly the baseline and the candidates only matter once training finds them useful. They are cached per form, computed on the CPU, and add no parameters beyond those two layers.

**What it cannot do (yet).** Candidates are encoded as *features*, not as strings the decoder can emit. The copy mechanism still points at the word's own characters, so a candidate lemma cannot be copied in; the hashed lemma bag is only a fuzzy hint of which lemmas are plausible. Stronger designs — candidate strings as an extra copy source, or appended to the T5 prompt — are not implemented.

```bash
python -m piethunder.cli fit -c config.yaml -c candidates.yaml     # candidates.yaml: the `model.candidates` block below
python -m piethunder.lexicon.precompute -c … -c … --split dev    # caches + oracle
```

`model.candidates` is top-level so that layering yaml files does not overwrite `model_config`. A dictionary built from the training set leaks the gold reading (mitigations: `min_count`, dropout, another corpus).

## Example: Collatinus for Latin (LASLA data)

Oracle on the dev set (how often the gold is among the candidates, before any model):

| | |
|---|---|
| Unknown forms | 0.6 % |
| Ambiguous forms | 60 % (3.6 candidates on average) |
| Gold **lemma** among candidates | 88.7 % |
| Gold **POS** among candidates | 93.0 % |

The model already reaches 97 % lemma and 97 % POS without help, so Collatinus covers *less* than the model predicts; any gain has to come from the forms the model gets wrong (unknown or ambiguous). The LASLA tags are derived from Collatinus' coarse codes by hand (the mapping is given below); lemma conventions agree (`u`/`v`, capitalised proper nouns). pycollatinus predates Python 3.10, so the source applies a small `collections` compatibility shim when it imports it.

### Collatinus tag mapping for the LASLA tagset
```yaml
model:
  candidates:
    inject: [emb, outs]
    pos_task: pos
    lemma_hash_dim: 64
    dropout: 0.2
    sources:
      - name: collatinus
        tag_map:             # first match wins; matched text is "<pos> <morph>[ UPPER]"
          - ["^n\\s.*UPPER", NOMpro]
          - ["^n\\b", NOMcom]
          - ["^a\\s.*UPPER", ADJqua]
          - ["^am\\b", [ADJcar, ADJord, ADJdis, ADJmul]]
          - ["^a\\b", ADJqua]
          - ["^v\\b", VER]
          - ["^ap\\b", [PROdem, PROind, PROpos, PROrel, PROint, ADJqua]]
          - ["^p\\b", [PROdem, PROrel, PROind, PROper, PROpos, PROint, PROref, PROpos.ref]]
          - ["^d\\b", [ADV, ADVneg, ADVrel, ADVint]]
          - ["^cd\\b", CONcoo]
          - ["^cr\\b", [CONsub, CONcoo]]
          - ["^c\\b", [CONsub, CONcoo]]
          - ["^rd\\b", [PRE, CONsub, ADV]]
          - ["^r\\b", PRE]
          - ["^(i|e|id)\\b", [INJ, ADV]]
          - ["^m\\b", [ADJcar, ADJord]]
```
The Collatinus codes are `n` noun, `a` adjective, `v` verb, `p` pronoun, `ap` determiner, `d` adverb, `c` subordinating and `cd` coordinating conjunction, `r` preposition, `rd` preposition/adverb/conjunction, `i` interjection, `am` numeral adjective, `m` letter or numeral.

Trained on the LASLA data with the best benchmark architecture, the candidate features gave a small gain on the test set:

{{< results file="collatinus" >}}

This is a single run (no seeds, no significance test), so treat it as suggestive.

