#!/usr/bin/env python
"""Write the traceability record of every model of the legacy repository.

    python scripts/legacy/provenance.py

Per model (`<pack>/<model>/PROVENANCE.json`, plus a section of its card): where the original archive was pulled from
(file URL, upstream release / Zenodo record, DOI), its sha256, when it was retrieved, what it was trained on (as recorded
in the archive), its licence and the evidence for it, and how it was converted (converter source hash, pie-thunder commit,
sha256 of the converted weights). Repository level: `PROVENANCE.md` (table) and `provenance.json` (all records).
Paths recorded in the archives that point into somebody's home directory are reduced to file names."""
import datetime, gzip, hashlib, json, os, re, subprocess, tarfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import port_legacy as P                                                    # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PIE_EXT = P.PIE_EXT
KEEP = ("modelname", "epochs", "cell", "num_layers", "hidden_size", "cemb_dim", "cemb_layers", "cemb_type", "wemb_dim",
        "dropout", "lr", "batch_size", "max_sent_len", "include_lm", "optimizer")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while c := f.read(1 << 20):
            h.update(c)
    return h.hexdigest()


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def day(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%d")


def clean_path(p):
    """File names only for absolute paths (they name other people's machines); relative paths are kept."""
    if not p:
        return None
    return os.path.basename(p) if os.path.isabs(p) else p


def archive_facts(tar_path):
    with tarfile.open(tar_path) as t:
        names = t.getnames()
        rd = lambda n: gzip.decompress(t.extractfile(n).read()) if n in names else None
        commit = (rd("pie-commit.zip") or b"").decode().strip() or None
        st = json.loads(rd("settings.zip") or b"{}")
    files = [clean_path(st.get(k)) for k in ("input_path", "dev_path", "test_path") if st.get(k)]
    return {"papie_commit": commit, "training_files": files, "settings": {k: st[k] for k in KEEP if k in st}}


def release_info(url, cache={}):
    m = re.match(r"https://github\.com/([^/]+/[^/]+)/releases/download/([^/]+)/", url)
    if not m:
        return {}
    repo, tag = m.groups()
    if (repo, tag) not in cache:
        d = P.gh_json(f"repos/{repo}/releases/tags/{tag}")
        cache[(repo, tag)] = {"repository": f"https://github.com/{repo}", "release_tag": tag, "release_page": d.get("html_url"),
                              "release_published": d.get("published_at"), "release_commit": d.get("target_commitish")}
    return cache[(repo, tag)]


def zenodo_info(url, upstream):
    m = re.search(r"zenodo\.org/records?/(\d+)", url)
    if not m:
        return {}
    d = upstream.get("zenodo", {}).get(m.group(1), {})
    return {"zenodo_record": f"https://zenodo.org/records/{m.group(1)}", "doi": d.get("doi"), "title": d.get("title"),
            "creators": d.get("creators"), "version": d.get("version")}


def main():
    converter = ROOT / "piethunder" / "scripts" / "convert_papie.py"
    tool = {"pie_extended_repository": git(PIE_EXT, "remote", "get-url", "origin"),
            "pie_extended_commit": git(PIE_EXT, "rev-parse", "--short", "HEAD"),
            "pie_extended_version": git(PIE_EXT, "describe", "--tags")}
    conv = {"tool": "piethunder.scripts.convert_papie, then piethunder.hub.export_model",
            "pie_thunder_commit": git(ROOT, "rev-parse", "--short", "HEAD"),
            "pie_thunder_worktree_modified": bool(git(ROOT, "status", "--porcelain", "--", "piethunder")),
            "converter_sha256": sha(converter), "hub_sha256": sha(ROOT / "piethunder" / "hub.py")}
    records = []
    for pack in P.PACKS:
        meta = json.loads((P.REPO / pack / "SOURCE.json").read_text())
        desc = {"pie_extended_module": pack, "title": meta["pie_extended_title"], "authors": meta["authors"],
                "language": meta["language"], "homepage": meta["homepage"]}
        for f in meta["files"]:
            if not f["file"].endswith(".tar"):
                continue
            stem = f["file"][:-4]
            mdir = P.REPO / pack / stem
            if not (mdir / "model.safetensors").exists():
                continue
            tar = P.SOURCES / pack / f["file"]
            rec = {"model": f"{pack}/{stem}",
                   "original": {"file": f["file"], "url": f["url"], "bytes": f["bytes"], "sha256": f["sha256"],
                                "retrieved": day(tar.stat().st_mtime), **release_info(f["url"]), **zenodo_info(f["url"], meta["upstream"])},
                   "pie_extended": {**desc, **tool},
                   "trained_with": archive_facts(tar),
                   "license": {"spdx": meta["license"], "evidence": meta["license_evidence"]},
                   "converted": {**conv, "converted_on": day((mdir / "model.safetensors").stat().st_mtime),
                                 "safetensors_sha256": sha(mdir / "model.safetensors"),
                                 "config_sha256": sha(mdir / "config.json"), "label_encoder_sha256": sha(mdir / "label_encoder.json")},
                   "note": "Weights are those of the original archive; only the container changed (no retraining)."}
            assert sha(tar) == f["sha256"], f"{tar} changed since it was downloaded"
            (mdir / "PROVENANCE.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf8")
            card = mdir / "README.md"
            text = card.read_text(encoding="utf8").split("\n## Provenance")[0].rstrip("\n")
            o = rec["original"]
            src = o.get("release_page") or o.get("zenodo_record") or o["url"]
            card.write_text(text + "\n\n## Provenance\n\n"
                            f"- Original file: `{o['file']}` ({o['bytes']} bytes, sha256 `{o['sha256']}`)\n"
                            f"- Downloaded from: {o['url']}\n- Upstream: {src}" + (f" (doi:{o['doi']})" if o.get("doi") else "") + "\n"
                            f"- Retrieved: {o['retrieved']}; part of the pie-extended pack `{pack}` ({tool['pie_extended_version']}, {tool['pie_extended_commit']})\n"
                            f"- Trained on (as recorded in the archive): {', '.join(rec['trained_with']['training_files']) or 'not recorded'}"
                            + (f"; PaPie commit `{rec['trained_with']['papie_commit']}`" if rec['trained_with']['papie_commit'] else "") + "\n"
                            f"- Licence: {rec['license']['spdx'] or 'not stated by the authors'}\n"
                            f"- Converted weights sha256: `{rec['converted']['safetensors_sha256']}`\n"
                            "- Full record: `PROVENANCE.json` in this folder.\n", encoding="utf8")
            records.append(rec)
    (P.REPO / "provenance.json").write_text(json.dumps(records, indent=1, ensure_ascii=False), encoding="utf8")
    rows = ["| Model | Original file | Pulled from | sha256 (original) | Licence |", "|---|---|---|---|---|"]
    for r in records:
        o = r["original"]
        rows.append(f"| `{r['model']}` | `{o['file']}` | {o.get('release_page') or o.get('zenodo_record') or o['url']} | `{o['sha256'][:16]}…` | "
                    f"{r['license']['spdx'] or 'not stated'} |")
    (P.REPO / "PROVENANCE.md").write_text(
        "# Provenance\n\nEvery model here is a legacy PaPie model taken unchanged from the pie-extended packs listed below, "
        "converted to pie-thunder format without retraining. Per-model details (download URL, upstream release/DOI, retrieval date, "
        "training files recorded in the archive, converter versions, hashes of the original and converted files) are in "
        "`<pack>/<model>/PROVENANCE.json` and all together in `provenance.json`.\n\n" + "\n".join(rows) + "\n", encoding="utf8")
    print(len(records), "records")


if __name__ == "__main__":
    main()
