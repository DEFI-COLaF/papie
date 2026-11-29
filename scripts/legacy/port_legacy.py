#!/usr/bin/env python
"""Port every legacy PaPie model of pie-extended into ONE pie-thunder repository (hub format, one variant per model).

    python scripts/legacy/port_legacy.py build   [--packs lasla fro ...]   # download -> convert -> export, resumable
    python scripts/legacy/port_legacy.py verify  [--packs ...]             # load every exported variant and annotate
    python scripts/legacy/port_legacy.py finish                            # repo card, LICENSES.md

Layout of the repository (default ~/dev/hf-models/pie-thunder-legacy-papie-model):

    <pack>/LICENSE | LICENSE_NOT_STATED.md    original licence (text), never invented
    <pack>/SOURCE.json                        every upstream file: url, sha256, size + upstream metadata
    <pack>/README.md                          what the pack is, provenance, how to cite
    <pack>/<model>/                           one pie-thunder model (config, label encoder, safetensors, card, PROVENANCE.json)
    <pack>/pipeline/                          non-model files of the pie-extended pack (tag mappings)
    pie_thunder.json                          manifest: variant "<pack>/<model>"

Only the 12 packs whose models are PaPie ``.tar`` files are ported (grc_grecy and grc_soter run spaCy / Soter).
Downloaded archives are untrusted data: they are kept in their own directory, read with torch's safe default
(``weights_only=True``), and never executed.
"""
import argparse, base64, hashlib, importlib, json, shutil, subprocess, sys, traceback, urllib.request
from pathlib import Path

PIE_EXT = Path.home() / "dev" / "nlp-pie-taggers"
# lasla, fro, frm and grc are NOT published: pie-thunder has native Latin, French (old/middle) and Greek models
EXCLUDED = ["lasla", "fro", "frm", "grc"]
PACKS = ["freem", "dum", "occ_cont", "osp", "hy_hye", "hy_hyw", "hy_xcl"]
HF_ROOT = Path.home() / "dev" / "hf-models"
REPO = HF_ROOT / "pie-thunder-legacy-papie-model"
SOURCES = HF_ROOT / "_legacy_sources"          # downloaded archives, outside the repository tree
WORK = HF_ROOT / "_legacy_work"                # converted checkpoints (deleted after export)
CC_TEXT = {"CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
           "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt"}
KNOWN = {"CC-BY-4.0", "CC-BY-SA-4.0", "MPL-2.0", "CC0-1.0"}   # anything else is reported, never guessed

# Licences that cannot be derived from the upstream metadata (written down, with the evidence).
NOT_STATED = {
    "dum": "The source repository (hipster-philology/middle-dutch-model) has no licence file and its README states none.",
    "freem": ("The FreEMlpm README licenses the corpus under CC BY 4.0 (link text) / CC BY-SA (link target) and the "
              "Presto and LGeRM parts under CC BY-NC-SA. Nothing says which licence covers the trained models."),
    "grc": ("The greek-lemmatization-data README says the licences are those of the original repositories and that "
            "converted data inherits them (Mozilla Public Licence among them); no licence is stated for the models."),
}
LANG = {"lasla": ["la"], "fro": ["fro"], "frm": ["frm"], "freem": ["fr"], "grc": ["grc"], "dum": ["dum"],
        "occ_cont": ["oc"], "osp": ["osp"], "hy_hye": ["hy"], "hy_hyw": ["hy"], "hy_xcl": ["xcl"]}


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout


def gh_json(path):
    out = run("gh", "api", path)
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {}


def http(url, dest=None):
    req = urllib.request.Request(url, headers={"User-Agent": "pie-thunder-legacy-port"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if dest is None:
            return r.read()
        tmp = dest.with_suffix(dest.suffix + ".part")
        h = hashlib.sha256()
        with open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
        tmp.rename(dest)
        return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_pack(pack):
    sys.path.insert(0, str(PIE_EXT))
    mod = importlib.import_module(f"pie_extended.models.{pack}")
    return mod.DESC, list(mod.DOWNLOADS)


def upstream_info(urls):
    """Licence + citation metadata of the places the files come from (GitHub repos, Zenodo records)."""
    info = {"github": {}, "zenodo": {}}
    for u in urls:
        parts = u.split("/")
        if "github.com" in u or "githubusercontent.com" in u:
            repo = "/".join(parts[3:5])
            if repo not in info["github"]:
                d = gh_json(f"repos/{repo}")
                info["github"][repo] = {"license": (d.get("license") or {}).get("spdx_id"), "description": d.get("description"),
                                        "html_url": d.get("html_url")}
        elif "zenodo.org" in u:
            rid = u.split("/records/")[-1].split("/record/")[-1].split("/")[0]
            if rid not in info["zenodo"]:
                d = json.loads(http(f"https://zenodo.org/api/records/{rid}"))
                m = d.get("metadata", {})
                info["zenodo"][rid] = {"license": (m.get("license") or {}).get("id"), "title": m.get("title"),
                                       "doi": d.get("doi"), "creators": [c.get("name") for c in m.get("creators", [])],
                                       "version": m.get("version")}
    return info


def decide_license(pack, info):
    """(spdx or None, evidence). Only what upstream states; never invented."""
    found = {}
    for repo, d in info["github"].items():
        if d["license"] and d["license"] != "NOASSERTION":
            found[f"github:{repo}"] = d["license"]
    for rid, d in info["zenodo"].items():
        if d["license"]:
            found[f"zenodo:{rid}"] = d["license"].upper().replace("CC-BY-4.0", "CC-BY-4.0")
    vals = set(v.upper() for v in found.values())
    if pack in NOT_STATED or not vals:
        return None, NOT_STATED.get(pack, "No licence found in the upstream metadata.")
    if len(vals) > 1:
        return None, f"Conflicting upstream licences: {found}"
    only = vals.pop()
    if only not in KNOWN:
        return None, f"Upstream states {found}, which this script does not know how to attach; add it to KNOWN/CC_TEXT."
    return only, f"Stated upstream: {found}"


def licence_text(spdx, info):
    for repo, d in info["github"].items():
        if d["license"] == spdx:
            c = gh_json(f"repos/{repo}/license").get("content")
            if c:
                return base64.b64decode(c).decode("utf8")
    if spdx in CC_TEXT:
        return http(CC_TEXT[spdx]).decode("utf8")
    return None


def build_pack(pack, limit=None):
    from piethunder.hub import export_model, update_manifest
    from piethunder.scripts.convert_papie import convert

    desc, files = load_pack(pack)
    src_dir, root = SOURCES / pack, REPO / pack
    src_dir.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    urls = [f.url for f in files]
    info = upstream_info(urls)
    spdx, evidence = decide_license(pack, info)

    records, failures = [], []
    for f in files:
        dest = src_dir / f.name
        if not dest.exists():
            print(f"[{pack}] download {f.name}", flush=True)
            http(f.url, dest)
        records.append({"file": f.name, "url": f.url, "bytes": dest.stat().st_size, "sha256": sha256(dest)})
    tars = [r for r in records if r["file"].endswith(".tar")]
    for r in records:
        if not r["file"].endswith(".tar"):                        # tag mappings of the pie-extended pipeline
            (root / "pipeline").mkdir(exist_ok=True)
            shutil.copy2(src_dir / r["file"], root / "pipeline" / r["file"])

    meta = {"pack": pack, "pie_extended_title": desc[0], "language": desc[1], "authors": list(desc[2]),
            "description": desc[3], "homepage": desc[4], "files": records, "upstream": info,
            "license": spdx, "license_evidence": evidence}
    (root / "SOURCE.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf8")
    if spdx:
        text = licence_text(spdx, info)
        (root / "LICENSE").write_text((f"{spdx}\n\n" if text is None else "") + (text or "Full text: https://spdx.org/licenses/" + spdx + ".html\n"), encoding="utf8")
    else:
        (root / "LICENSE_NOT_STATED.md").write_text(
            f"# Licence not stated\n\nThe original authors do not state a licence for the `{pack}` models in a form this "
            f"conversion could rely on, so none is claimed or invented here.\n\n{evidence}\n\nSources: " +
            ", ".join(f"`{u}`" for u in sorted(set(urls))) + "\n\nSettle this with the model's authors before making the repository public.\n", encoding="utf8")

    for r in (tars[:limit] if limit else tars):
        stem = r["file"][:-4]
        out_dir = root / stem
        if (out_dir / "model.safetensors").exists():
            continue
        try:
            wd = WORK / pack / stem
            wd.mkdir(parents=True, exist_ok=True)
            convert(str(src_dir / r["file"]), str(wd))
            ckpt = next(wd.glob("*.ckpt"))
            note = (f"Converted from the legacy PaPie model `{r['file']}` of the pie-extended pack `{pack}` "
                    f"({desc[0]}), authors: {', '.join(desc[2])}. Original: {r['url']} (sha256 `{r['sha256']}`). "
                    f"Licence: {spdx or 'not stated by the authors'}. The weights are identical to the original; "
                    "only the container changed.")
            export_model(ckpt, out_dir, license=spdx, languages=LANG[pack], description=f"{desc[0]}: {desc[3]} (task file `{stem}`)",
                         dataset_note=note, name=f"{pack}/{stem}")
            (out_dir / "PROVENANCE.json").write_text(json.dumps({**r, "pack": pack, "converted_with": "piethunder.scripts.convert_papie",
                                                                 "license": spdx}, indent=1), encoding="utf8")
            update_manifest(REPO, f"{pack}/{stem}", description=f"{desc[0]} ({stem})", languages=LANG[pack],
                            dataset_note="Legacy PaPie model converted without retraining; see each folder's card.")
            shutil.rmtree(wd, ignore_errors=True)
            print(f"[{pack}] exported {stem}", flush=True)
        except Exception as e:                                      # keep going: report, never hide
            failures.append({"file": r["file"], "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
            print(f"[{pack}] FAILED {stem}: {type(e).__name__}: {e}", flush=True)
    if failures:
        (root / "CONVERSION_FAILURES.json").write_text(json.dumps(failures, indent=1), encoding="utf8")
    (root / "README.md").write_text(pack_card(pack, meta, tars), encoding="utf8")
    return failures


def pack_card(pack, meta, tars):
    lic = meta["license"] or "not stated by the authors (see `LICENSE_NOT_STATED.md`)"
    lines = [f"# {pack}: {meta['pie_extended_title']}", "", meta["description"], "",
             f"- Language code: `{meta['language']}`", f"- Authors (pie-extended): {', '.join(meta['authors'])}",
             f"- Original licence: **{lic}**", f"- Source: {meta['homepage']}", "",
             "Legacy PaPie models converted to pie-thunder without retraining. Each folder is one model "
             "(one PaPie task file); the original archive's sha256 is in `SOURCE.json`.", "",
             "| Model | Original file | sha256 |", "|---|---|---|"]
    for r in tars:
        lines.append(f"| `{r['file'][:-4]}` | `{r['file']}` | `{r['sha256'][:16]}…` |")
    cites = [f"{d['title']} (doi:{d['doi']}), {', '.join(d['creators'])}" for d in meta["upstream"]["zenodo"].values()]
    if cites:
        lines += ["", "## Cite", ""] + [f"- {c}" for c in cites]
    return "\n".join(lines) + "\n"


def verify(packs):
    from piethunder.hub import from_pretrained
    manifest = json.loads((REPO / "pie_thunder.json").read_text())
    bad = []
    for v in manifest["variants"]:
        if packs and v.split("/")[0] not in packs:
            continue
        try:
            tagger = from_pretrained(str(REPO), variant=v)
            out = tagger.annotate([["Arma", "virumque", "cano"]])
            assert out and len(out[0]) == 3, out
            print("ok  ", v, flush=True)
        except Exception as e:
            bad.append((v, f"{type(e).__name__}: {e}"))
            print("FAIL", v, type(e).__name__, str(e)[:150], flush=True)
    print(f"{len(manifest['variants']) - len(bad)} loadable, {len(bad)} failed")
    return bad


def finish():
    rows = []
    for pack in PACKS:
        f = REPO / pack / "SOURCE.json"
        if f.exists():
            m = json.loads(f.read_text())
            n = len([d for d in (REPO / pack).iterdir() if (d / "model.safetensors").exists()])
            rows.append(f"| `{pack}` | {n} | {m['license'] or 'not stated'} | {m['homepage']} |")
    (REPO / "LICENSES.md").write_text(
        "# Licences\n\nEvery pack keeps the licence its authors gave the original models; where none is stated, none is claimed.\n"
        "The licence text is in each pack folder (`LICENSE`, or `LICENSE_NOT_STATED.md`).\n\n"
        "| Pack | Models | Original licence | Source |\n|---|---|---|---|\n" + "\n".join(rows) + "\n", encoding="utf8")
    skipped = []
    for pack in PACKS:
        f = REPO / pack / "CONVERSION_FAILURES.json"
        if f.exists():
            skipped += [(pack, x["file"], x["error"]) for x in json.loads(f.read_text())]
    if skipped:
        (REPO / "NOT_CONVERTED.md").write_text(
            "# Not converted\n\nThese legacy PaPie models are in pie-extended but could not be converted: pie-thunder does not port the "
            "PaPie feature they use, and they were deliberately left out.\n\n| Pack | Original file | Reason |\n|---|---|---|\n" +
            "\n".join(f"| `{p}` | `{n}` | {e} |" for p, n, e in skipped) + "\n", encoding="utf8")
    card = REPO / "README.md"
    if not card.exists():
        return
    text = card.read_text(encoding="utf8")
    if "license: other" not in text:
        text = text.replace("library_name: pie-thunder", "library_name: pie-thunder\nlicense: other\nlicense_name: per-model\nlicense_link: https://huggingface.co/biblissima-textes/pie-thunder-legacy-papie-model/blob/main/LICENSES.md", 1)
    if (REPO / "NOT_CONVERTED.md").exists() and "NOT_CONVERTED.md" not in text:
        text += "\n## Not converted\n\nSee `NOT_CONVERTED.md`: models that need PaPie features pie-thunder does not port (custom character-RNN cell).\n"
    card.write_text(text.replace("Several variants of one model", "Legacy PaPie models of pie-extended, converted to pie-thunder "
                                 "(no retraining). **Licences differ per pack: see `LICENSES.md`.** Several variants", 1) if "Legacy PaPie" not in text else text,
                    encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "verify", "finish"])
    ap.add_argument("--packs", nargs="*", default=PACKS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N models of each pack (test runs)")
    a = ap.parse_args()
    REPO.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        allfail = {p: build_pack(p, a.limit) for p in a.packs}
        finish()
        print({p: len(f) for p, f in allfail.items()})
    elif a.cmd == "verify":
        verify(a.packs)
    else:
        finish()


if __name__ == "__main__":
    main()
