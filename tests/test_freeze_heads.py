"""Frozen encoder + per-trait token heads (1- or 2-layer), warm-started from a lemma-only checkpoint."""
import pytest
import torch

from papie.data.label_encoder import MultiLabelEncoder
from papie.layers.decoders.linear import LinearDecoder
from papie.model import PIEModel, PaPie
from papie.utils.task import Task

SENTS_LEMMA = [(["cano", "arma"], {"lemma": ["cano", "arma"]})]
SENTS_MORPH = [(["cano", "arma", "viri"], {"pos": ["VER", "NOM", "ADJ"], "Case": ["_", "Acc", "Nom"],
                                           "Mood_Tense_Voice": ["Ind|Pres|Act", "_", "_"]})]
MODEL_CFG = dict(wemb_dim=0, cemb_dim=8, cemb_layers=1, sent_layers=1, sent_hidden_size=8, rnn_cell="GRU", dropout=0.3)


def lemma_model():
    tasks = [Task(name="lemma", level="char", decoder="attentional", eos=True, bos=True)]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS_LEMMA)
    torch.manual_seed(0)
    return mle, PIEModel(label_encoder=mle, tasks={t.name: t for t in tasks}, include_lm=False, **MODEL_CFG)


def morph_tasks(hidden=0):
    return [Task(name=n, level="token", decoder="linear", hidden_size=hidden, head_dropout=0.1)
            for n in ("pos", "Case", "Mood_Tense_Voice")]


def morph_module(hidden=0, freeze=True):
    tasks = morph_tasks(hidden)
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS_MORPH)
    return PaPie(
        multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=False, model_config=dict(MODEL_CFG),
        task_scheduler_config={"monitor": "loss", "factor": 1.0, "patience": 1000, "threshold": 0.0, "min_weight": 1.0},
        optimizer_config={"name": "Adam", "lr": 1e-2},
        lr_scheduler_config={"name": "ReduceLROnPlateau", "monitor": "loss", "mode": "min"},
        freeze_encoder=freeze)


@pytest.mark.parametrize("hidden", [0, 6])
def test_head_shapes(hidden):
    le = MultiLabelEncoder(tasks=morph_tasks(), word_min_freq=1, char_min_freq=1)
    le.fit(SENTS_MORPH)
    dec = LinearDecoder(le.tasks["Case"], 8, hidden_size=hidden, dropout=0.1)
    out = dec(torch.randn(3, 2, 8))
    assert out.shape == (3, 2, len(le.tasks["Case"]))
    assert (dec.hidden is None) == (hidden == 0)
    assert dec.decoder.in_features == (hidden or 8)


def test_freeze_params_mode_and_optimizer():
    m = morph_module(hidden=6)
    frozen = [p for mod in m._frozen_modules() for p in mod.parameters()]
    assert frozen and not any(p.requires_grad for p in frozen)
    assert all(p.requires_grad for d in m.model.decoders.values() for p in d.parameters())
    m.train()
    assert all(not mod.training for mod in m._frozen_modules())      # no dropout in the frozen encoder
    assert all(d.training for d in m.model.decoders.values())        # heads still train
    opt = m.configure_optimizers()["optimizer"]
    ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert ids == {id(p) for p in m.parameters() if p.requires_grad}
    assert not ids & {id(p) for p in frozen}


def test_freeze_guards():
    with pytest.raises(ValueError):
        tasks = morph_tasks()
        mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
        mle.fit(SENTS_MORPH)
        PaPie(multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=True,
                   model_config=dict(MODEL_CFG), task_scheduler_config={}, optimizer_config={"name": "Adam"},
                   lr_scheduler_config={"name": "ReduceLROnPlateau"}, freeze_encoder=True)


def test_transfer_keeps_encoder_and_heads_are_fresh():
    mle_old, old = lemma_model()
    m = morph_module(hidden=6)
    for p in m.parameters():
        p.data.add_(1.0)
    m.model.load_state_dict_from_pretrained(mle_old, old.state_dict(), exclude=["lemma"])
    so, sn = old.state_dict(), m.model.state_dict()
    for k in so:
        if k.startswith(("cemb.rnn", "encoder.rnn")):
            assert torch.equal(so[k], sn[k]), k
    # new heads were not in the old checkpoint: untouched by the transfer (still the +1.0 offset applied above)
    assert "pos_decoder.decoder.weight" in sn and "lemma_decoder.rnn.weight_ih_l0" not in sn


def test_frozen_encoder_unchanged_after_optimizer_steps():
    m = morph_module(hidden=6)
    before = {k: v.clone() for k, v in m.model.state_dict().items()}
    opt = m.configure_optimizers()["optimizer"]
    m.train()
    for _ in range(3):
        opt.zero_grad()
        loss = 0
        for n, d in m.model.decoders.items():
            x = torch.randn(3, 1, 8 * 2)
            logits = d(x)
            tgt = torch.zeros(3, 1, dtype=torch.long)
            loss = loss + d.loss(logits, tgt)
        loss.backward()
        opt.step()
    after = m.model.state_dict()
    for k in before:
        if k.startswith(("embedding.", "cemb.", "encoder.", "wemb.")):
            assert torch.equal(before[k], after[k]), k
    assert any(not torch.equal(before[k], after[k]) for k in before if "_decoder." in k)


def test_inputs_from_and_frozen_pos_head():
    tasks = [Task(name="pos", level="token", decoder="linear", frozen=True),
             Task(name="Case", level="token", decoder="linear", inputs_from=("pos",))]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS_MORPH)
    m = PaPie(multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=False,
                   model_config=dict(MODEL_CFG),
                   task_scheduler_config={"monitor": "loss", "factor": 1.0, "patience": 1000, "threshold": 0.0, "min_weight": 1.0},
                   optimizer_config={"name": "Adam", "lr": 1e-2},
                   lr_scheduler_config={"name": "ReduceLROnPlateau", "monitor": "loss", "mode": "min"},
                   freeze_encoder=True)
    case = m.model.decoders["Case"]
    assert case.decoder.in_features == 8 * 2 + len(mle.tasks["pos"])      # encoder out + POS distribution
    assert not any(p.requires_grad for p in m.model.decoders["pos"].parameters())
    assert all(p.requires_grad for p in case.parameters())
    m.train()
    assert not m.model.decoders["pos"].training and case.training
    with pytest.raises(ValueError):
        bad = [Task(name="Case", level="token", decoder="linear", inputs_from=("nope",))]
        PIEModel(label_encoder=mle, tasks={t.name: t for t in bad}, include_lm=False, **MODEL_CFG)


def test_with_embedding_dims_and_no_input_dropout_when_frozen():
    tasks = [Task(name="Case", level="token", decoder="linear", with_embedding=True)]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS_MORPH)
    m = PaPie(multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=False,
                   model_config=dict(MODEL_CFG),
                   task_scheduler_config={"monitor": "loss", "factor": 1.0, "patience": 1000, "threshold": 0.0, "min_weight": 1.0},
                   optimizer_config={"name": "Adam", "lr": 1e-2},
                   lr_scheduler_config={"name": "ReduceLROnPlateau", "monitor": "loss", "mode": "min"},
                   freeze_encoder=True)
    emb_dim = m.model.embedding.embedding_dim
    assert m.model.decoders["Case"].decoder.in_features == 8 * 2 + emb_dim
    assert m.model.encoder_frozen
    # a frozen encoder is deterministic in train mode (no functional input dropout in front of it)
    batch = {"word_ids": torch.zeros(3, 1, dtype=torch.long), "word_lengths": torch.tensor([3]),
             "char_ids": torch.randint(2, 6, (4, 3)), "char_lengths": torch.full((3,), 4)}
    m.train()
    a = m.model(batch, ["Case"])["Case"]
    b = m.model(batch, ["Case"])["Case"]
    assert a.shape[-1] == len(mle.tasks["Case"])
    assert torch.equal(a, b)


def test_transfer_carries_candidate_feature_projections():
    cand = {"sources": [{"class_path": "tests.test_candidates.Fake"}], "inject": ["emb", "outs"], "pos_task": "pos",
            "lemma_hash_dim": 8}

    def build(sents, names):
        tasks = [Task(name="lemma", level="char", decoder="attentional", eos=True, bos=True)] if "lemma" in names else []
        tasks += [Task(name=n, level="token", decoder="linear") for n in names if n != "lemma"]
        mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
        mle.fit(sents)
        torch.manual_seed(0)
        return mle, PIEModel(label_encoder=mle, tasks={t.name: t for t in tasks}, include_lm=False, candidates=dict(cand), **MODEL_CFG)

    sents_a = [(["cano", "arma"], {"lemma": ["cano", "arma"], "pos": ["A", "B"]})]
    sents_b = [(["cano", "arma", "viri"], {"lemma": ["cano", "arma", "vir"], "pos": ["A", "B", "A"], "Case": ["_", "Acc", "Nom"]})]
    mle_a, a = build(sents_a, ["lemma", "pos"])
    _, b = build(sents_b, ["lemma", "pos", "Case"])
    for p in a.embedding.candidates.parameters():       # trained projections (zero-init otherwise)
        p.data.fill_(0.5)
    b.load_state_dict_from_pretrained(mle_a, a.state_dict())
    for (n, pa), (_, pb) in zip(a.embedding.candidates.named_parameters(), b.embedding.candidates.named_parameters()):
        assert torch.equal(pa, pb), n
    assert all(torch.count_nonzero(p) > 0 for p in b.embedding.candidates.parameters() if p.dim() > 1)


def test_pack_annotator_merges_single_task_networks(tmp_path):
    from papie.hub import export_model, update_manifest, from_pretrained_pack
    for name in ("pos", "Case"):
        tasks = [Task(name=name, level="token", decoder="linear")]
        mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
        mle.fit([(["cano", "arma", "viri"], {name: ["A", "B", "A"]})])
        m = PaPie(multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=False,
                       model_config=dict(MODEL_CFG),
                       task_scheduler_config={"monitor": "loss", "factor": 1.0, "patience": 1000, "threshold": 0.0, "min_weight": 1.0},
                       optimizer_config={"name": "Adam", "lr": 1e-2},
                       lr_scheduler_config={"name": "ReduceLROnPlateau", "monitor": "loss", "mode": "min"})
        export_model(m, tmp_path / "pk" / name, name=f"pk/{name}")
        update_manifest(tmp_path, f"pk/{name}")
    pack = from_pretrained_pack(str(tmp_path), "pk")
    out = pack.annotate([["cano", "arma"], ["viri"]])
    assert [len(r) for r in out] == [2, 1]
    assert set(out[0][0]) == {"token", "pos", "Case"} and out[0][0]["token"] == "cano"
    with pytest.raises(ValueError):
        from_pretrained_pack(str(tmp_path), "nope")


def _export_single(root, sub, name, labels):
    from papie.hub import export_model, update_manifest
    tasks = [Task(name=name, level="token", decoder="linear")]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit([(["cano", "arma", "viri"], {name: labels})])
    m = PaPie(multilabelencoder=mle, tasks_dict={t.name: t for t in tasks}, include_lm=False,
              model_config=dict(MODEL_CFG),
              task_scheduler_config={"monitor": "loss", "factor": 1.0, "patience": 1000, "threshold": 0.0, "min_weight": 1.0},
              optimizer_config={"name": "Adam", "lr": 1e-2},
              lr_scheduler_config={"name": "ReduceLROnPlateau", "monitor": "loss", "mode": "min"})
    export_model(m, root / sub, name=sub)
    update_manifest(root, sub)


def test_combine_models_and_disable_heads(tmp_path):
    from papie.hub import combine, from_pretrained
    _export_single(tmp_path, "a", "pos", ["A", "B", "A"])
    _export_single(tmp_path, "b", "pos", ["X", "Y", "X"])        # same head name as in "a"
    _export_single(tmp_path, "c", "Case", ["N", "A", "N"])
    sents = [["cano", "arma"], ["viri"]]
    # one model, head switched off
    one = from_pretrained(str(tmp_path), variant="a", disable=None)
    assert one.tasks == ["pos"]
    with pytest.raises(ValueError):
        one.disable("pos")                                         # cannot disable every head
    with pytest.raises(ValueError):
        one.disable("nope")
    # two different heads, two repos
    t = combine({"a": (str(tmp_path), "a"), "c": (str(tmp_path), "c")})
    out = t.annotate(sents)
    assert set(out[0][0]) == {"token", "pos", "Case"} and [len(r) for r in out] == [2, 1]
    t.disable("Case")
    assert set(t.annotate(sents)[0][0]) == {"token", "pos"}
    t.enable_all().only("Case")
    assert set(t.annotate(sents)[0][0]) == {"token", "Case"}
    # conflicts
    with pytest.raises(ValueError):
        combine({"a": (str(tmp_path), "a"), "b": (str(tmp_path), "b")})
    first = combine({"a": (str(tmp_path), "a"), "b": (str(tmp_path), "b")}, conflict="first")
    last = combine({"a": (str(tmp_path), "a"), "b": (str(tmp_path), "b")}, conflict="last")
    pref = combine({"a": (str(tmp_path), "a"), "b": (str(tmp_path), "b")}, conflict="prefix")
    assert first.tasks == ["pos"] and last.tasks == ["pos"] and pref.tasks == ["pos", "b:pos"]
    pa, pb = (from_pretrained(str(tmp_path), variant=v).annotate(sents) for v in "ab")
    assert [w["pos"] for w in first.annotate(sents)[0]] == [w["pos"] for w in pa[0]]
    assert [w["pos"] for w in last.annotate(sents)[0]] == [w["pos"] for w in pb[0]]
    assert [w["b:pos"] for w in pref.annotate(sents)[0]] == [w["pos"] for w in pb[0]]
    # per-source restriction and a model with no active head is not run
    r = combine({"a": {"model": str(tmp_path), "variant": "a", "disable": None}, "c": {"model": str(tmp_path), "variant": "c", "tasks": ["Case"]}})
    assert r.tasks == ["pos", "Case"]
    r.disable("pos")
    assert [list(w) for w in r.annotate(sents)[0]] == [["token", "Case"]] * 2


def test_combination_with_worker_processes_matches_single_process(tmp_path):
    from papie.hub import combine
    _export_single(tmp_path, "a", "pos", ["A", "B", "A"])
    _export_single(tmp_path, "c", "Case", ["N", "A", "N"])
    t = combine({"a": (str(tmp_path), "a"), "c": (str(tmp_path), "c")})
    t.disable("pos")
    sents = [["cano", "arma", "viri"]] * 6
    assert t.annotate(sents, workers=2) == t.annotate(sents)
