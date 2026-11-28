# pie-thunder

A PyTorch-Lightning library for **lemmatization and tagging** (POS, morphology) of historical languages, adapted from [Pie / PaPie](https://github.com/emanjavacas/pie). Nothing in it is tied to a language.

- Several lemma decoders: attentional, copy/pointer, Levenshtein, masked non-autoregressive, small T5.
- Source encoders: character BiRNN, frozen ByT5, or a tiny byte-level T5 that you can distil.
- Opt-in extras: candidate (lemma/POS) features from a dictionary or analyzer, silver-data pretraining, fine-tuning and vocabulary transfer, input noise, rare-lemma upsampling, INT8 CPU inference.

```bash
pip install -e ".[dev]"
python -m piethunder.cli fit  -c configs/oc_lemma_pos.yaml
python -m piethunder.cli test -c configs/oc_lemma_pos.yaml --ckpt_path path/to/best.ckpt
python -m pytest -q
```

Documentation (Hugo site, sources in `docs/site/`): `hugo --source docs/site`, or the published pages when GitHub Pages is enabled. It covers the architecture, every option, the API reference and benchmarks.
