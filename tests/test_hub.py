"""Export / load / push of published models (no network: the Hub client is mocked)."""
import json
from unittest import mock

import pytest
import torch

from piethunder import hub
from piethunder.data.label_encoder import MultiLabelEncoder
from piethunder.model import PieThunder
from piethunder.utils.task import Task

SENTS = [(["cano", "arma", "viri"], {"lemma": ["cano", "arma", "vir"], "pos": ["VER", "NOM", "NOM"]}),
         (["arma", "cano"], {"lemma": ["arma", "cano"], "pos": ["NOM", "VER"]})]


def tiny_model():
    tasks = [Task(name="lemma", level="char", decoder="advanced_attentional", eos=True, bos=True,
                  use_copy=True, source_init=True),
             Task(name="pos", level="token", decoder="linear")]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS)
    torch.manual_seed(0)
    return PieThunder(multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=False,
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
        assert inst.create_repo.call_args.kwargs["private"] is True
        assert inst.upload_folder.call_args.kwargs["repo_id"] == "org/name"
        hub.push_to_hub(out, "org/name", private=False)
        assert inst.create_repo.call_args.kwargs["private"] is False
    with pytest.raises(FileNotFoundError):
        hub.push_to_hub(tmp_path, "org/name")


def test_from_pretrained_downloads_only_model_files(tmp_path):
    out = hub.export_model(tiny_model(), tmp_path / "m")
    with mock.patch("huggingface_hub.snapshot_download", return_value=str(out)) as dl:
        tagger = hub.from_pretrained("org/name", revision="abc123")
    kw = dl.call_args.kwargs
    assert kw["repo_id"] == "org/name" and kw["revision"] == "abc123"
    assert set(kw["allow_patterns"]) == {"config.json", "label_encoder.json", "model.safetensors", "README.md"}
    assert tagger.annotate([["cano", "arma"]])[0][0]["token"] == "cano"
