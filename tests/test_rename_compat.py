import json
import importlib


def test_legacy_module_name_resolves_to_papie():
    import papie.model
    old = importlib.import_module("piethunder.model")
    assert old is papie.model and old.PieThunder is papie.model.PaPie


def test_legacy_manifest_is_read(tmp_path):
    from papie.hub import _read_manifest, available_variants
    (tmp_path / "pie_thunder.json").write_text(json.dumps({"format_version": 1, "variants": {"a": {"path": "a"}}}))
    assert _read_manifest(tmp_path)["variants"]["a"]["path"] == "a"
    assert available_variants(tmp_path) == ["a"]
