#!/usr/bin/env python
"""BibTeX for every model of the legacy repository: <pack>/CITATION.bib, a combined CITATIONS.bib, and a "Cite" line
in each model card. Entries come from the sources themselves (Zenodo records, ACL Anthology, the FreEMlpm README) or are
built from the provenance records (GitHub releases: authors as listed in pie-extended, release date, tag); nothing else.

    python scripts/legacy/citations.py
"""
import json, sys, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import port_legacy as P                                                    # noqa: E402

TEX = {"é": "{\\'e}", "è": "{\\`e}", "ê": "{\\^e}", "ë": "{\\\"e}", "à": "{\\`a}", "ô": "{\\^o}", "ç": "{\\c{c}}", "ï": "{\\\"i}"}
MONTH = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
tex = lambda s: "".join(TEX.get(c, c) for c in s)

PIE_THUNDER = """@software{pie_thunder_2026,
  author    = {N{\\'e}dey, Oriane and Bawden, Rachel and Sagot, Beno{\\^i}t and Cl{\\'e}rice, Thibault},
  title     = {pie-thunder: lemmatization and tagging for historical languages},
  year      = {2026},
  month     = nov,
  url       = {https://github.com/DEFI-COLaF/pie-thunder},
  note      = {Format of the converted models; software release date 2026-11-28}
}"""
PAPIE = """@inproceedings{manjavacas-etal-2019-improving,
    title = "Improving Lemmatization of Non-Standard Languages with Joint Learning",
    author = "Manjavacas, Enrique  and
      K{\\'a}d{\\'a}r, {\\'A}kos  and
      Kestemont, Mike",
    editor = "Burstein, Jill  and
      Doran, Christy  and
      Solorio, Thamar",
    booktitle = "Proceedings of the 2019 Conference of the {N}orth {A}merican Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies, Volume 1 (Long and Short Papers)",
    month = jun,
    year = "2019",
    address = "Minneapolis, Minnesota",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/N19-1153/",
    doi = "10.18653/v1/N19-1153",
    pages = "1493--1503"
}"""
FREEM = """@software{gabay_simon_2022_6481300,
  author       = {Gabay, Simon and
                  Cl{\\'e}rice, Thibault and
                  Gille Levenson, Matthias and
                  Camps, Jean-Baptiste and
                  Tanguy, Jean-Baptiste},
  title        = {{FreEM-corpora/FreEMlpm: FreEM LPM (Lemma, POS-tags, Morphology) corpus}},
  month        = apr,
  year         = 2022,
  publisher    = {Zenodo},
  version      = {4.0.1},
  doi          = {10.5281/zenodo.6481300},
  url          = {https://doi.org/10.5281/zenodo.6481300},
  note         = {Corpus and models repository (the pie-extended pack uses its release v4, 2022-01-17); entry as given in its README}
}

@inproceedings{gabay:hal-03018381,
  title     = {{Standardizing linguistic data: method and tools for annotating (pre-orthographic) French}},
  author    = {Gabay, Simon and Cl{\\'e}rice, Thibault and Camps, Jean-Baptiste and Tanguy, Jean-Baptiste and Gille-Levenson, Matthias},
  url       = {https://hal.archives-ouvertes.fr/hal-03018381},
  booktitle = {{Proceedings of the 2nd International Digital Tools \\& Uses Congress (DTUC '20)}},
  address   = {Hammamet, Tunisia},
  year      = {2020},
  month     = oct,
  doi       = {10.1145/3423603.3423996}
}

@article{jdmdh:7161,
  title   = {{Corpus and Models for Lemmatisation and POS-tagging of Classical French Theatre}},
  author  = {Jean-Baptiste Camps and Simon Gabay and Paul Fi{\\`e}vre and Thibault Cl{\\'e}rice and Florian Cafiero},
  url     = {https://jdmdh.episciences.org/7161},
  doi     = {10.46298/jdmdh.6485},
  journal = {{Journal of Data Mining \\& Digital Humanities}},
  volume  = {{2021}},
  year    = {2021},
  month   = feb
}"""
ACL_HY = """@inproceedings{vidal-gorene-etal-2024-cross,
    title = "Cross-Dialectal Transfer and Zero-Shot Learning for {A}rmenian Varieties: A Comparative Analysis of {RNN}s, Transformers and {LLM}s",
    author = "Vidal-Gor{\\`e}ne, Chahan  and
      Tomeh, Nadi  and
      Khurshudyan, Victoria",
    editor = {H{\\"a}m{\\"a}l{\\"a}inen, Mika  and
      {\\"O}hman, Emily  and
      Miyagawa, So  and
      Alnajjar, Khalid  and
      Bizzoni, Yuri},
    booktitle = "Proceedings of the 4th International Conference on Natural Language Processing for Digital Humanities",
    month = nov,
    year = "2024",
    address = "Miami, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.nlp4dh-1.42/",
    doi = "10.18653/v1/2024.nlp4dh-1.42",
    pages = "438--449"
}"""


def zenodo_entry(rec, key):
    d = json.loads(urllib.request.urlopen(urllib.request.Request(
        rec["zenodo_record"].replace("zenodo.org/records/", "zenodo.org/api/records/"), headers={"User-Agent": "pie-thunder-legacy-port"})).read())
    m = d["metadata"]
    y, mo, _ = m["publication_date"].split("-")
    authors = " and ".join(tex(c["name"]) for c in m["creators"])
    return (f"@software{{{key},\n  author    = {{{authors}}},\n  title     = {{{{{m['title']}}}}},\n  year      = {{{y}}},\n"
            f"  month     = {MONTH[int(mo) - 1]},\n  publisher = {{Zenodo}},\n  version   = {{{m.get('version')}}},\n"
            f"  doi       = {{{d['doi']}}},\n  url       = {{https://doi.org/{d['doi']}}}\n}}")


def release_entry(key, authors, title, rec, note):
    o = rec["original"]
    y, mo, _ = o["release_published"].split("-", 2)
    a = " and ".join(tex(f"{a.split()[-1]}, {' '.join(a.split()[:-1])}") for a in authors)
    return (f"@misc{{{key},\n  author       = {{{a}}},\n  title        = {{{{{title}}}}},\n  year         = {{{y}}},\n  month        = {MONTH[int(mo) - 1]},\n"
            f"  howpublished = {{GitHub release {o['release_tag']}}},\n  url          = {{{o['release_page']}}},\n  note         = {{{note}}}\n}}")


def main():
    recs = json.loads((P.REPO / "provenance.json").read_text())
    first = {}
    for r in recs:
        first.setdefault(r["model"].split("/")[0], r)
    blocks = {}
    for pack, r in first.items():
        a = r["pie_extended"]["authors"]
        if pack.startswith("hy_"):
            blocks[pack] = [zenodo_entry(r["original"], f"vidal_gorene_{pack}_zenodo"), ACL_HY]
        elif pack == "freem":
            blocks[pack] = [FREEM]
        elif pack == "occ_cont":
            blocks[pack] = [release_entry("nedey_janes_modeles_papie_2024", a, "modeles-papie: releases of PaPie models in the context of COLaF (Occitan)", r,
                                          "Authors as listed in the pie-extended pack; the licence is CC0-1.0")]
        elif pack == "dum":
            blocks[pack] = [release_entry("kestemont_middle_dutch_2020", a, "middle-dutch-model: Middle Dutch lemmatisation and POS models for Pie", r,
                                          "Authors as listed in the pie-extended pack; the repository states no licence")]
        elif pack == "osp":
            blocks[pack] = [release_entry("clerice_dummy_models_castillan_2026", a, "dummy-models: placeholder lemmatisation and POS-tagging models for Old Castilian", r,
                                          "Placeholder models; the repository states no licence")]
    allb = []
    for pack, entries in blocks.items():
        text = "% " + pack + ": cite the first entries (source of the model), then the architecture and the format.\n\n" + \
               "\n\n".join(entries + [PAPIE, PIE_THUNDER]) + "\n"
        (P.REPO / pack / "CITATION.bib").write_text(text, encoding="utf8")
        allb.append(f"% ===== {pack} =====\n" + "\n\n".join(entries))
        for r in recs:
            if r["model"].split("/")[0] == pack:
                card = P.REPO / r["model"] / "README.md"
                lines = [l for l in card.read_text(encoding="utf8").split("\n") if not l.startswith("- Cite:")]
                text = "\n".join(lines).rstrip("\n") + f"\n- Cite: `{pack}/CITATION.bib` (source of the model, PaPie, pie-thunder); all entries in `CITATIONS.bib` at the root of the repository.\n"
                card.write_text(text, encoding="utf8")
    (P.REPO / "CITATIONS.bib").write_text("% Sources of the models (one block per pack), then the architecture and the format shared by all.\n\n" +
                                          "\n\n".join(allb) + "\n\n% ===== shared =====\n" + PAPIE + "\n\n" + PIE_THUNDER + "\n", encoding="utf8")
    print({p: len(e) for p, e in blocks.items()})


if __name__ == "__main__":
    main()
