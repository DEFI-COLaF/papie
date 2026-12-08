"""Export / load / push of published models (no network: the Hub client is mocked)."""
import json
from unittest import mock

import pytest
import torch

from papie import hub
from papie.data.label_encoder import MultiLabelEncoder
from papie.model import PaPie
from papie.utils.task import Task

SENTS = [(["cano", "arma", "viri"], {"lemma": ["cano", "arma", "vir"], "pos": ["VER", "NOM", "NOM"]}),
         (["arma", "cano"], {"lemma": ["arma", "cano"], "pos": ["NOM", "VER"]})]


def tiny_model():
    tasks = [Task(name="lemma", level="char", decoder="advanced_attentional", eos=True, bos=True,
                  use_copy=True, source_init=True),
             Task(name="pos", level="token", decoder="linear")]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS)
    torch.manual_seed(0)
    return PaPie(multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=False,
                      model_config=dict(wemb_dim=0, cemb_dim=8, cemb_layers=1, sent_layers=1, sent_hidden_size=8,
                                        rnn_cell="GRU", dropout=0.0),
                      task_scheduler_config={}, optimizer_config={}, lr_scheduler_config={})


def test_roundtrip_predictions_identical(tmp_path):
    model = tiny_model()
    out = hub.export_model(model, tmp_path / "m", license="cc-by-4.0", languages=["la"], max_sent_len=3)
    loaded = hub.load_model(out)
    sents = [["cano", "arma", "viri"], ["arma"], ["cano", "arma", "viri", "cano", "arma"]]   # incl. one longer than max_sent_len
    ref = hub.Annotator(model, max_sent_len=3).annotate(sents)
    got = loaded.annotate(sents)
    assert got == ref and [len(s) for s in got] == [3, 1, 5]
    assert set(got[0][0]) == {"token", "lemma", "pos"}


def test_no_pickle_no_duplicates_and_slim_labels(tmp_path):
    out = hub.export_model(tiny_model(), tmp_path / "m")
    from safetensors import safe_open
    with safe_open(str(out / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
    assert keys and not any(k.startswith("model.embedding.") for k in keys)
    labels = json.loads((out / "label_encoder.json").read_text())
    assert labels["known_tokens"] == [] and "tasks" in labels
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "config.json", "label_encoder.json", "model.safetensors"]
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["format_version"] == hub.FORMAT_VERSION and cfg["tasks"]["lemma"]["decoder"] == "advanced_attentional"


def test_card_states_only_what_is_given(tmp_path):
    out = hub.export_model(tiny_model(), tmp_path / "m")                       # no license, no metrics
    card = (out / "README.md").read_text()
    assert "license:" not in card and "## Results" not in card and "`pos` tagset" in card
    out2 = hub.export_model(tiny_model(), tmp_path / "m2", license="mit", metrics={"test:lemma_accuracy": 0.97})
    card2 = (out2 / "README.md").read_text()
    assert "license: mit" in card2 and "0.9700" in card2


def test_unsupported_models_are_refused(tmp_path):
    model = tiny_model()
    model.hparams  # noqa
    fake = {"hyper_parameters": {"multilabelencoder": model.multilabelencoder, "tasks_dict": model.tasks,
                                 "include_lm": False, "model_config": {"source_encoder": "soter"}},
            "state_dict": model.state_dict()}
    torch.save(fake, tmp_path / "x.ckpt")
    with pytest.raises(ValueError, match="external encoder"):
        hub.export_model(tmp_path / "x.ckpt", tmp_path / "o")


def test_newer_format_is_rejected(tmp_path):
    out = hub.export_model(tiny_model(), tmp_path / "m")
    cfg = json.loads((out / "config.json").read_text())
    cfg["format_version"] = 99
    (out / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="upgrade"):
        hub.load_model(out)


def test_weight_mismatch_is_reported(tmp_path):
    out = hub.export_model(tiny_model(), tmp_path / "m")
    cfg = json.loads((out / "config.json").read_text())
    cfg["model_config"]["cemb_dim"] = 16
    (out / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(Exception):
        hub.load_model(out)


def test_push_is_private_by_default_and_checks_folder(tmp_path):
    out = hub.export_model(tiny_model(), tmp_path / "m")
    with mock.patch("huggingface_hub.HfApi") as api:
        hub.push_to_hub(out, "org/name")
        inst = api.return_value
        assert inst.create_repo.call_args.kwargs["private"] is True               # new repositories start private
        assert not inst.update_repo_settings.called                                # a routine push never changes visibility
        assert inst.upload_folder.call_args.kwargs["repo_id"] == "org/name"
        hub.push_to_hub(out, "org/name", private=False)
        assert inst.update_repo_settings.call_args.kwargs["private"] is False      # explicit request only
    with pytest.raises(FileNotFoundError):
        hub.push_to_hub(tmp_path, "org/name")


def test_from_pretrained_downloads_only_model_files(tmp_path):
    from huggingface_hub.errors import EntryNotFoundError
    out = hub.export_model(tiny_model(), tmp_path / "m")
    with mock.patch("huggingface_hub.hf_hub_download", side_effect=EntryNotFoundError("no manifest")), \
            mock.patch("huggingface_hub.snapshot_download", return_value=str(out)) as dl:
        tagger = hub.from_pretrained("org/name", revision="abc123")
    kw = dl.call_args.kwargs
    assert kw["repo_id"] == "org/name" and kw["revision"] == "abc123"
    assert set(kw["allow_patterns"]) == {"config.json", "label_encoder.json", "model.safetensors", "README.md"}
    assert tagger.annotate([["cano", "arma"]])[0][0]["token"] == "cano"


# ----------------------------------------------------------------------------------- candidates and variants
def fake_cands(form):
    return [("arma", "NOM"), ("armo", "VER")] if form == "arma" else []


def tiny_model_with_candidates():
    model = tiny_model()
    tasks = list(model.tasks.values())
    cand = {"inject": ["emb", "outs"], "pos_task": "pos", "lemma_hash_dim": 4,
            "sources": [{"name": "callable", "function": "tests.test_hub:fake_cands", "cache_path": "/local/cache.json"}]}
    torch.manual_seed(1)
    m = PaPie(multilabelencoder=model.multilabelencoder, tasks_dict=model.tasks, include_lm=False,
                   model_config=dict(wemb_dim=0, cemb_dim=8, cemb_layers=1, sent_layers=1, sent_hidden_size=8,
                                     rnn_cell="GRU", dropout=0.0),
                   task_scheduler_config={}, optimizer_config={}, lr_scheduler_config={}, candidates=cand)
    for p in m.model.embedding.candidates.parameters():   # make the candidate path matter
        torch.nn.init.normal_(p, std=1.0)
    return m


def test_candidate_weights_survive_export_and_paths_are_removed(tmp_path):
    model = tiny_model_with_candidates()
    out = hub.export_model(model, tmp_path / "m")
    from safetensors import safe_open
    with safe_open(str(out / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
    assert any(k.startswith("model.embedding.candidates.") for k in keys)          # not mistaken for an alias
    assert not any(k.startswith("model.embedding.cemb_rnn.") for k in keys)
    cfg = json.loads((out / "config.json").read_text())
    assert "cache_path" not in cfg["candidates"]["sources"][0]
    sents = [["arma", "cano"], ["cano", "arma", "viri"]]
    assert hub.load_model(out).annotate(sents) == hub.Annotator(model).annotate(sents)


def test_local_paths_are_stripped_from_collatinus_sources():
    pub = hub.public_candidates({"sources": [{"name": "collatinus", "package_path": "/home/x/collatinus-python",
                                              "cache_path": "runs/c.json", "tag_map": [["^n", "NOMcom"]]}]})
    assert pub["sources"] == [{"name": "collatinus", "tag_map": [["^n", "NOMcom"]]}]


def test_dictionary_candidate_sources_are_refused(tmp_path):
    with pytest.raises(ValueError, match="cannot be exported"):
        hub.public_candidates({"sources": [{"name": "dictionary", "path": "x.tsv"}]})


def test_missing_dependency_message(tmp_path):
    out = hub.export_model(tiny_model_with_candidates(), tmp_path / "m")
    cfg = json.loads((out / "config.json").read_text())
    cfg["candidates"]["sources"] = [{"name": "collatinus"}]
    cfg["requires"] = ["pycollatinus"]
    (out / "config.json").write_text(json.dumps(cfg))
    with mock.patch.dict("sys.modules", {"pycollatinus": None}):
        with pytest.raises(ImportError, match="pip install pycollatinus"):
            hub.load_model(out)


def make_repo(tmp_path):
    root = tmp_path / "repo"
    base, cand = tiny_model(), tiny_model_with_candidates()
    hub.export_model(base, root / "base")
    hub.update_manifest(root, "base", description="no candidates", metrics={"test:lemma_accuracy": 0.97})
    hub.export_model(cand, root / "with-candidates")
    hub.update_manifest(root, "with-candidates", description="with candidates", requires=["x"])
    return root, base, cand


def test_variants_default_and_choice(tmp_path):
    root, base, cand = make_repo(tmp_path)
    assert hub.available_variants(root) == ["base", "with-candidates"]
    sents = [["arma", "cano"]]
    assert hub.from_pretrained(root).variant == "base"                               # first registered = default
    assert hub.from_pretrained(root).annotate(sents) == hub.Annotator(base).annotate(sents)
    chosen = hub.from_pretrained(root, variant="with-candidates")
    assert chosen.variant == "with-candidates" and chosen.annotate(sents) == hub.Annotator(cand).annotate(sents)
    card = (root / "README.md").read_text()
    assert "`base` *(default)*" in card and "with-candidates" in card and "0.9700" in card
    hub.update_manifest(root, "with-candidates", description="x", make_default=True, license="cc-by-4.0")
    assert "license: cc-by-4.0" in (root / "README.md").read_text()
    assert hub.from_pretrained(root).variant == "with-candidates"


def test_unknown_variant_and_single_model_folders(tmp_path):
    root, *_ = make_repo(tmp_path)
    with pytest.raises(ValueError, match="available"):
        hub.from_pretrained(root, variant="nope")
    single = hub.export_model(tiny_model(), tmp_path / "single")
    assert hub.available_variants(single) == [] and hub.from_pretrained(single).variant is None
    with pytest.raises(ValueError, match="single-model"):
        hub.from_pretrained(single, variant="base")


def test_hub_variant_downloads_only_that_variant(tmp_path):
    root, *_ = make_repo(tmp_path)
    manifest = root / "papie.json"
    with mock.patch("huggingface_hub.hf_hub_download", return_value=str(manifest)), \
            mock.patch("huggingface_hub.snapshot_download", return_value=str(root)) as dl:
        tagger = hub.from_pretrained("org/name", variant="with-candidates", revision="abc")
    assert tagger.variant == "with-candidates"
    patterns = dl.call_args.kwargs["allow_patterns"]
    assert "with-candidates/model.safetensors" in patterns and not any(p.startswith("base/") for p in patterns)
    assert dl.call_args.kwargs["revision"] == "abc"


def test_push_checks_every_variant(tmp_path):
    root, *_ = make_repo(tmp_path)
    (root / "base" / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="base/model.safetensors"):
        hub.push_to_hub(root, "org/name")


def test_missing_manifest_means_single_model_but_other_errors_surface(tmp_path):
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
    out = hub.export_model(tiny_model(), tmp_path / "m")
    with mock.patch("huggingface_hub.hf_hub_download", side_effect=EntryNotFoundError("no manifest")), \
            mock.patch("huggingface_hub.snapshot_download", return_value=str(out)):
        assert hub.from_pretrained("org/single").variant is None
    resp = mock.Mock(status_code=401, headers={})
    with mock.patch("huggingface_hub.hf_hub_download", side_effect=RepositoryNotFoundError("private?", response=resp)):
        with pytest.raises(RepositoryNotFoundError):                              # not mistaken for a single-model repo
            hub.from_pretrained("org/private")


def test_parallel_workers_give_the_same_annotations(tmp_path):
    out = hub.export_model(tiny_model(), tmp_path / "m", max_sent_len=4)
    tagger = hub.load_model(out)
    sents = [["cano", "arma", "viri"][: 1 + i % 3] * (1 + i % 3) for i in range(23)] + [["arma"] * 9]   # varied lengths, one chunked
    ref = tagger.annotate(sents)
    assert tagger.annotate(sents, workers=2, shard_size=5) == ref          # order and content preserved
    assert tagger.annotate(sents[:1], workers=4) == ref[:1]                 # fewer sentences than workers
    with pytest.raises(ValueError, match="exported model"):
        hub.Annotator(tiny_model()).annotate(sents, workers=2)


def test_max_lemma_len_bounds_the_decoder_and_survives_export(tmp_path):
    from papie.hub import export_model, from_pretrained
    model = tiny_model()                            # untrained: it never emits <eos>, so it runs to the limit
    model.tasks["lemma"].max_lemma_len = 7
    export_model(model, tmp_path / "m", name="m")
    t = from_pretrained(str(tmp_path / "m"))
    assert t._max_lemma_len() == 7
    assert all(len(w["lemma"]) <= 7 for w in t.annotate([["cano", "arma"]])[0])
    t.set_max_lemma_len(30)
    assert any(len(w["lemma"]) > 7 for w in t.annotate([["cano", "arma"]])[0])
    assert from_pretrained(str(tmp_path / "m"), max_lemma_len=3)._max_lemma_len() == 3


def test_lexicon_restricts_lemmas_and_pos(tmp_path):
    from papie.hub import from_pretrained
    model = tiny_model()
    from papie.hub import export_model
    export_model(model, tmp_path / "m", name="m")
    t = from_pretrained(str(tmp_path / "m"))
    sents = [["cano", "arma", "viri"], ["zzz"]]
    free = t.annotate(sents)
    A, B = [l for l in t.model.model.label_encoder.tasks["pos"].table if not l.startswith("<")][:2]
    lex = {"cano": [("canto", A), "cano"], "arma": [("armum", B)], "viri": ["vir", "virus", "viri"]}
    t.set_lexicon(lex)
    out = t.annotate(sents)
    assert out[0][0]["lemma"] in ("canto", "cano") and out[0][1]["lemma"] == "armum"
    assert out[0][2]["lemma"] in lex["viri"]
    assert out[1][0] == free[1][0]                                  # unknown word: the model's free output, POS included
    assert all(w["pos"] for s in out for w in s)                    # POS at all times
    # POS restricted to the lexicon's tags for the chosen lemma
    t.set_lexicon({"cano": [("canto", B)], "arma": [("armum", A)]})
    o = t.annotate(sents)
    assert o[0][0]["pos"] == B and o[0][1]["pos"] == A
    # a function, 'unknown="form"', and switching it off
    t.set_lexicon(lambda f: [(f.upper(), A)] if f == "cano" else [], unknown="form")
    o = t.annotate(sents)
    assert o[0][0]["lemma"] == "CANO" and o[0][1]["lemma"] == "arma" and o[1][0]["lemma"] == "zzz"
    t.clear_lexicon()
    assert t.annotate(sents) == free
    with pytest.raises(ValueError):
        t.set_lexicon({"cano": ["x"]}).annotate(sents * 3, workers=2)
