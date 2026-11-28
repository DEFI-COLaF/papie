from pathlib import Path

import yaml

from piethunder.silver import _concat_tsv, format_silver, plan_silver, read_raw

CFG = {
    "tasks": [{"name": "lemma"}],
    "data": {"path_train": "gold.tsv", "multilabelencoder": {"path": "mle.json", "char_encoding": "byte"}},
    "model": {"model_config": {"x": 1}},
    "trainer": {"max_epochs": 50, "callbacks": [
        {"class_path": "lightning.pytorch.callbacks.EarlyStopping", "init_args": {"patience": 5}},
        {"class_path": "lightning.pytorch.callbacks.ModelCheckpoint", "init_args": {"dirpath": "m/", "save_top_k": 1}},
        {"class_path": "lightning.pytorch.callbacks.LearningRateMonitor"}],
        "logger": [{"class_path": "lightning.pytorch.loggers.CSVLogger", "init_args": {"name": "run"}}]},
}


def test_plan_stages(tmp_path):
    a, b = plan_silver(CFG, "silver.tsv", 3, tmp_path)
    assert a["data"]["path_train"] == "silver.tsv" and a["trainer"]["max_epochs"] == 3
    names = [c["class_path"].rsplit(".", 1)[-1] for c in a["trainer"]["callbacks"]]
    assert "EarlyStopping" not in names and names.count("ModelCheckpoint") == 1 and "LearningRateMonitor" in names
    ck = [c for c in a["trainer"]["callbacks"] if c["class_path"].endswith("ModelCheckpoint")][0]["init_args"]
    assert ck["save_last"] and ck["save_top_k"] == 0
    assert a["trainer"]["logger"][0]["init_args"]["name"] == "run_silver"
    # stage B = original config + warm start, same label encoder
    assert b["data"]["path_train"] == "gold.tsv" and b["trainer"]["max_epochs"] == 50
    assert b["model"]["init_from"] == str(Path(tmp_path) / "silver_ckpt" / "last.ckpt")
    assert a["data"]["multilabelencoder"]["path"] == b["data"]["multilabelencoder"]["path"] != "mle.json"
    assert CFG["data"]["path_train"] == "gold.tsv" and "init_from" not in CFG["model"]  # input untouched
    assert any(c["class_path"].endswith("EarlyStopping") for c in b["trainer"]["callbacks"])
    yaml.safe_dump(a), yaml.safe_dump(b)


def test_plan_rejects_zero_epochs(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        plan_silver(CFG, "s.tsv", 0, tmp_path)


def test_concat_tsv_single_header(tmp_path):
    (tmp_path / "a.tsv").write_text("token\tlemma\nx\ty\n\n")
    (tmp_path / "b.tsv").write_text("token\tlemma\nz\tw\n")
    n = _concat_tsv(tmp_path / "o.tsv", [tmp_path / "a.tsv", tmp_path / "b.tsv"])
    text = (tmp_path / "o.tsv").read_text()
    assert n == 2 and text.count("token\tlemma") == 1 and "z\tw" in text


def test_read_raw_both_formats(tmp_path):
    (tmp_path / "p.txt").write_text("lo gat manja\nel gos\n")
    (tmp_path / "t.tsv").write_text("lo\t_\ngat\t_\n\nel\t_\n")
    assert read_raw(tmp_path / "p.txt") == [["lo", "gat", "manja"], ["el", "gos"]]
    assert read_raw(tmp_path / "t.tsv") == [["lo", "gat"], ["el"]]


def test_format_silver_columns():
    out = format_silver([["lo", "gat"], ["el"]], {"lemma": ["lo", "gat", "el"], "pos": ["DET", "NOUN", "DET"]},
                        {"lemma": 1, "pos": 3})
    rows = [r.split("\t") for r in out.strip("\n").split("\n")]
    assert rows[0] == ["token", "lemma", "col2", "pos"]
    assert rows[1] == ["lo", "lo", "_", "DET"] and rows[3] == [""] and rows[4] == ["el", "el", "_", "DET"]
