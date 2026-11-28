#!/usr/bin/env python
"""Generate the documentation diagrams (assets/diagrams/*.svg). Run: python tools/make_diagrams.py
Boxes and arrows only; colours come from CSS classes in static/css/site.css (light/dark aware)."""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "assets" / "diagrams"
CH = 7.4  # approx glyph width at 13px, for box sizing


class D:
    def __init__(self, w, h):
        self.w, self.h, self.parts, self.boxes = w, h, [], {}

    def box(self, key, x, y, label, w=None, h=None, cls="", sub=None):
        lines = label.split("\n")
        w = w or max(len(max(lines, key=len)), len(sub or "")) * CH + 26
        h = h or 22 + 17 * len(lines) + (14 if sub else 0)
        self.boxes[key] = (x, y, w, h)
        self.parts.append(f'<rect class="bx {cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>')
        ty = y + h / 2 - (len(lines) - 1) * 8.5 - (6 if sub else 0) + 4.5
        for i, l in enumerate(lines):
            self.parts.append(f'<text class="t" x="{x + w/2}" y="{ty + 17*i}" text-anchor="middle">{escape(l)}</text>')
        if sub:
            self.parts.append(f'<text class="s" x="{x + w/2}" y="{ty + 17*len(lines) - 2}" text-anchor="middle">{escape(sub)}</text>')
        return key

    def frame(self, x, y, w, h, title=None):
        self.parts.append(f'<rect class="fr" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>')
        if title:
            self.parts.append(f'<text class="s" x="{x+12}" y="{y+16}">{escape(title)}</text>')

    def text(self, x, y, s, cls="s", anchor="middle"):
        self.parts.append(f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}">{escape(s)}</text>')

    def _pt(self, key, side):
        x, y, w, h = self.boxes[key]
        return {"l": (x, y + h/2), "r": (x + w, y + h/2), "t": (x + w/2, y), "b": (x + w/2, y + h)}[side]

    def arrow(self, a, b, sa="r", sb="l", label=None, dashed=False, bend=None):
        (x1, y1), (x2, y2) = self._pt(a, sa), self._pt(b, sb)
        cls = "ar da" if dashed else "ar"
        if bend is not None:  # elbow via an intermediate y (for returning loops)
            d = f"M{x1},{y1} L{x1},{bend} L{x2},{bend} L{x2},{y2}"
        elif abs(y1 - y2) < 1 or abs(x1 - x2) < 1:
            d = f"M{x1},{y1} L{x2},{y2}"
        elif sa in "lr" and sb in "tb":  # horizontal, then vertical into the target
            d = f"M{x1},{y1} L{x2},{y1} L{x2},{y2}"
        else:
            mx = (x1 + x2) / 2
            d = f"M{x1},{y1} L{mx},{y1} L{mx},{y2} L{x2},{y2}"
        self.parts.append(f'<path class="{cls}" d="{d}" marker-end="url(#ah)"/>')
        if label:
            lx, ly = ((x1 + x2) / 2, min(y1, y2) - 6) if bend is None else ((x1 + x2) / 2, bend - 6)
            self.text(lx, ly, label)

    def row(self, y, items, x0=10, gap=34, cls_of=None):
        x, keys = x0, []
        for key, label, *rest in items:
            sub = rest[0] if rest else None
            cls = (cls_of or {}).get(key, "")
            self.box(key, x, y, label, cls=cls, sub=sub)
            x += self.boxes[key][2] + gap
            keys.append(key)
        for a, b in zip(keys, keys[1:]):
            self.arrow(a, b)
        return x - gap

    def save(self, name):
        svg = (f'<svg class="dg" viewBox="0 0 {self.w} {self.h}" xmlns="http://www.w3.org/2000/svg" role="img">'
               '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
               '<path d="M0,0 L10,5 L0,10 z" class="ahp"/></marker></defs>' + "".join(self.parts) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg, encoding="utf8")


def pipeline():
    d = D(900, 150)
    d.row(20, [("w", "tokens", "form per line"), ("e", "Embedding", "word + char BiRNN"),
               ("s", "Sentence encoder", "BiLSTM / GRU (optional)")], cls_of={"e": "acc"})
    d.box("lem", 600, 20, "Lemma decoder", sub="char level, one per word", cls="acc")
    d.box("pos", 600, 95, "Linear head", sub="POS / morphology", cls="acc")
    d.arrow("s", "lem"); d.arrow("s", "pos")
    d.save("pipeline")


def embedding():
    d = D(860, 190)
    d.row(30, [("c", "characters\nof one word"), ("em", "char embedding"), ("r", "char BiRNN", "1+ layers")], cls_of={"r": "acc"})
    d.box("o", 520, 8, "per-char states", sub="attended by the lemma decoder")
    d.box("h", 520, 78, "last hidden state", sub="= word vector")
    d.arrow("r", "o"); d.arrow("r", "h")
    d.box("wv", 520, 140, "+ word embedding (optional)", w=d.boxes["h"][2], h=34, cls="dim")
    d.arrow("h", "wv", "b", "t", dashed=True)
    d.save("embedding")


def sentence_encoder():
    d = D(860, 110)
    d.box("a", 10, 20, "word vectors\nw1 … wn")
    d.box("b", 260, 20, "BiLSTM / BiGRU\nover the sentence", cls="acc")
    d.box("c", 560, 20, "contextual vectors\nh1 … hn")
    d.arrow("a", "b"); d.arrow("b", "c")
    d.save("sentence_encoder")


def attentional():
    d = D(900, 270)
    d.box("ctx", 10, 20, "word's context\n(sentence vector)")
    d.box("src", 10, 120, "per-char states\nof the source word")
    d.box("rnn", 270, 60, "RNN cell", sub="state h", cls="acc")
    d.box("att", 270, 160, "attention", sub="over source states", cls="acc")
    d.box("mix", 520, 60, "softmax\nover characters", cls="acc")
    d.box("cp", 520, 160, "copy distribution", sub="optional (pointer-generator)", cls="dim")
    d.box("out", 740, 60, "next char")
    d.arrow("ctx", "rnn"); d.arrow("src", "att"); d.arrow("rnn", "att", "b", "t")
    d.arrow("att", "mix", "r", "b"); d.arrow("rnn", "mix"); d.arrow("att", "cp", dashed=True)
    d.arrow("cp", "mix", "t", "b", dashed=True); d.arrow("mix", "out")
    d.arrow("out", "rnn", "b", "b", label="feed back (greedy / teacher forcing)", bend=250)
    d.save("attentional")


def masked():
    d = D(900, 220)
    d.box("src", 10, 20, "per-char states\nof the source word")
    d.box("len", 10, 120, "length head", sub="predicts target length", cls="dim")
    d.box("m", 280, 70, "[MASK] × length", sub="target skeleton")
    d.box("r", 520, 70, "Transformer layer", sub="cross-attention to source", cls="acc")
    d.box("o", 760, 70, "characters")
    d.arrow("src", "r", "r", "t"); d.arrow("len", "m"); d.arrow("m", "r"); d.arrow("r", "o")
    d.arrow("o", "m", "b", "b", label="refine: re-mask low-confidence characters, repeat", bend=200)
    d.save("masked")


def levenshtein():
    d = D(900, 190)
    d.row(30, [("s", "source word", "a r m a"), ("p", "edit predictor", "per source char"),
               ("e", "edits", "COPY · DELETE · REPLACE\n+ bounded insertions")], cls_of={"p": "acc"})
    d.box("t", 700, 30, "target word", sub="applied in one pass")
    d.arrow("e", "t")
    d.text(450, 150, "Trained against an edit-distance alignment of source and gold; no autoregression.")
    d.save("levenshtein")


def linear():
    d = D(760, 120)
    d.row(30, [("v", "word vector", "after sentence encoder"), ("l", "Linear", "d → #tags"), ("s", "softmax"), ("t", "tag", "POS / morph")],
          cls_of={"l": "acc"})
    d.save("linear")


def soter():
    d = D(940, 270)
    d.box("p", 10, 20, "<spaced form> <sep> left words\n<tgt> form </tgt> right words", sub="one prompt per word, as bytes")
    d.box("e", 10, 120, "T5 encoder", sub="3 layers, d = 128", cls="acc", w=300)
    d.arrow("p", "e", "b", "t")
    d.box("st", 400, 120, "target-span byte states", sub="outs_scope: target")
    d.box("pr", 400, 20, "whole-prompt states", sub="outs_scope: prompt")
    d.box("wv", 700, 120, "word vector", sub="mean + Linear + LayerNorm")
    d.arrow("e", "st"); d.arrow("e", "pr", "r", "l", dashed=True); d.arrow("st", "wv")
    d.text(560, 85, "decoder memory", "s")
    d.text(780, 210, "→ POS head / sentence vector")
    d.box("note", 10, 205, "frozen after distillation; the byte vocabulary has 387 ids", w=420, h=30, cls="dim")
    d.save("soter")


def distill():
    d = D(940, 250)
    d.box("txt", 10, 90, "plain text\n(NFD bytes)")
    d.box("t", 250, 20, "teacher (frozen)", sub="ByT5-small, 12 layers, d = 1472", cls="dim", w=300)
    d.box("s", 250, 150, "student (trained)", sub="3 layers, d = 128 + prompt tokens", cls="acc", w=300)
    d.arrow("txt", "t", "r", "l"); d.arrow("txt", "s", "r", "l")
    d.box("ht", 640, 20, "teacher states", sub="target-word bytes")
    d.box("hs", 640, 150, "student states", sub="→ Linear d_s → d_t")
    d.arrow("t", "ht"); d.arrow("s", "hs")
    d.box("l", 640, 92, "1 − cos(Wh_s, h_t)", w=200, h=34, cls="acc")
    d.arrow("ht", "l", "b", "t"); d.arrow("hs", "l", "t", "b")
    d.save("distill")


def joint():
    d = D(940, 270)
    d.box("p", 10, 100, "masked prompt", sub="target form removed")
    d.box("s", 220, 100, "student encoder", cls="acc")
    d.arrow("p", "s")
    d.box("f", 440, 20, "feature loss", sub="vs. frozen teacher", cls="dim")
    d.box("dec", 440, 100, "T5 decoder", sub="cross-attends to prompt states", cls="acc")
    d.box("w", 700, 100, "refilled word", sub="exact match ≈ 10 %")
    d.box("ce", 700, 190, "fill loss (cross-entropy)", w=210, h=34, cls="dim")
    d.arrow("s", "f", "r", "l", dashed=True); d.arrow("s", "dec"); d.arrow("dec", "w"); d.arrow("w", "ce", "b", "t")
    d.text(560, 255, "L = feature + λ · fill; the decoder then initialises lemma fine-tuning.")
    d.save("joint")


def t5decoder():
    d = D(900, 230)
    d.box("e", 10, 20, "frozen encoder", sub="prompt states", cls="dim")
    d.box("m", 260, 20, "memory projection")
    d.box("x", 260, 120, "T5 decoder", sub="self-attn + cross-attn, 3 layers", cls="acc")
    d.box("o", 560, 120, "byte logits", sub="untied output layer")
    d.box("l", 740, 120, "lemma", sub="greedy decode")
    d.arrow("e", "m"); d.arrow("m", "x", "b", "t"); d.arrow("x", "o"); d.arrow("o", "l")
    d.arrow("l", "x", "b", "b", label="previous bytes", bend=205)
    d.save("t5decoder")


def candidates():
    d = D(960, 270)
    d.box("f", 10, 100, "form", w=70)
    d.box("a", 130, 20, "dictionary (TSV)", cls="dim")
    d.box("b", 130, 100, "analyzer\n(e.g. Collatinus)", cls="dim")
    d.box("c", 130, 190, "callable / class", cls="dim")
    for k in "abc":
        d.arrow("f", k)
    d.box("fe", 400, 80, "features per word", sub="POS multi-hot · counts ·\nunknown / ambiguous · hashed lemmas", w=250, h=74, cls="acc")
    for k in "abc":
        d.arrow(k, "fe")
    d.box("p", 700, 40, "zero-init Linear", cls="acc")
    d.box("emb", 700, 120, "+ word vector")
    d.box("out", 700, 190, "+ per-char states")
    d.arrow("fe", "p"); d.arrow("p", "emb", "b", "t"); d.arrow("emb", "out", "b", "t", dashed=True)
    d.text(480, 262, "cached per form · random candidate dropout in training · starts exactly at the baseline")
    d.save("candidates")


def profile():
    d = D(820, 190)
    d.parts.append('<rect class="bx acc" x="10" y="40" width="540" height="40" rx="6"/>')
    d.parts.append('<rect class="bx" x="550" y="40" width="260" height="40" rx="6"/>')
    d.text(280, 65, "lemma decoder loop — 66 %", "t"); d.text(680, 65, "rest — 34 %", "t")
    d.text(280, 100, "many tiny steps, Linear layers → INT8 helps (≈1.5×)")
    d.text(680, 100, "embedding · sentence encoder · POS")
    d.text(410, 150, "CPU time of one prediction pass (copy-decoder model). ONNX export covers only the right part.")
    d.save("profile")


def silver():
    d = D(1020, 240)
    d.box("raw", 10, 100, "raw text", sub="no labels")
    d.box("an", 190, 100, "annotator", sub="a trained model (annotate)", cls="dim")
    d.box("sv", 450, 100, "silver TSV", sub="automatic labels")
    d.arrow("raw", "an"); d.arrow("an", "sv")
    d.box("p1", 620, 30, "phase 1: silver", sub="--silver-epochs N, no early stopping", cls="acc", w=240)
    d.box("ck", 620, 100, "silver checkpoint", sub="last.ckpt", w=240)
    d.box("p2", 620, 170, "phase 2: gold", sub="warm start, fresh optimizer, early stopping", cls="acc", w=240)
    d.box("best", 890, 170, "best model", w=110)
    d.arrow("sv", "p1", "r", "l"); d.arrow("p1", "ck", "b", "t"); d.arrow("ck", "p2", "b", "t"); d.arrow("p2", "best")
    d.text(210, 220, "one label encoder, built from gold + silver, serves both phases")
    d.save("silver")


def noise():
    d = D(940, 200)
    d.box("w", 10, 30, "training sentence", sub="arma virumque cano")
    d.box("n", 250, 30, "noise strategies", sub="case · diacritics · typos · spelling", cls="acc", w=270)
    d.box("x", 570, 30, "noised input", sub="ARMA virumque cánó", w=190)
    d.box("m", 810, 30, "model", w=100)
    d.arrow("w", "n"); d.arrow("n", "x"); d.arrow("x", "m")
    d.box("g", 570, 120, "gold labels (lemma, POS)", sub="never changed", w=250, cls="dim")
    d.arrow("g", "m", "r", "b")
    d.save("noise")


def sampling():
    d = D(980, 220)
    d.box("a", 10, 40, "training sentences")
    d.box("b", 230, 40, "lemma frequencies", sub="counted once", cls="dim")
    d.box("c", 450, 40, "sentence weights", sub="rare lemma → heavy", cls="acc")
    d.box("e", 670, 40, "weighted sampler", sub="with replacement", cls="acc")
    d.box("f", 670, 130, "batches", sub="rare lemmas seen more often")
    d.arrow("a", "b"); d.arrow("b", "c"); d.arrow("c", "e"); d.arrow("e", "f", "b", "t")
    d.text(300, 175, "weight = max (or mean) over the sentence's tokens of (reference_count / count) ^ alpha")
    d.save("sampling")


def candidates_wiring():
    d = D(1000, 330)
    d.box("ch", 10, 140, "characters\nof the word", h=48)
    d.box("rnn", 150, 140, "char BiRNN", cls="acc", h=48)
    d.box("emb", 320, 20, "word vector", sub="emb", h=48, w=120)
    d.box("outs", 320, 262, "per-char states", sub="outs", h=48, w=120)
    d.box("pe", 500, 27, "+", w=36, h=34, cls="acc")
    d.box("po", 500, 269, "+", w=36, h=34, cls="acc")
    d.box("enc", 590, 20, "sentence encoder", sub="optional BiRNN", h=48, w=190)
    d.box("heads", 830, 4, "POS / morph heads", h=32, w=160)
    d.box("ctx", 830, 48, "lemma decoder: context", h=32, w=160)
    d.box("att", 590, 262, "lemma decoder: attention", sub="over the word's states", h=48, w=190)
    d.box("ft", 443, 135, "candidate features", sub="from the word's form", h=48, w=150, cls="acc")
    d.box("src", 660, 135, "sources", sub="dictionary · analyzer", h=48, w=170, cls="dim")
    d.arrow("ch", "rnn"); d.arrow("rnn", "emb"); d.arrow("rnn", "outs")
    d.arrow("emb", "pe"); d.arrow("outs", "po")
    d.arrow("pe", "enc"); d.arrow("po", "att")
    d.arrow("enc", "heads", "r", "l"); d.arrow("enc", "ctx", "r", "l")
    d.arrow("src", "ft", "l", "r", dashed=True)
    d.arrow("ft", "pe", "t", "b", dashed=True)
    d.arrow("ft", "po", "b", "t", dashed=True)
    d.text(528, 100, "Linear → emb dim", anchor="start")
    d.text(528, 226, "Linear → outs dim", anchor="start")
    d.save("candidates_wiring")


def finetune():
    d = D(1000, 290)
    d.box("ck", 10, 110, "trained checkpoint", sub="yours or a converted PaPie one", w=230)
    d.box("a", 350, 20, "same architecture and labels", sub="init_from  (exact load)", cls="acc", w=250)
    d.box("b", 350, 110, "new corpus / language / tags", sub="init_from_mode: transfer", cls="acc", w=250)
    d.box("c", 350, 200, "frozen T5 encoder (soter)", sub="soter_config.checkpoint · freeze: false to tune it", cls="acc", w=340)
    d.box("f", 760, 110, "fit on your data", sub="fresh optimizer · early stopping", w=230, h=50)
    d.arrow("ck", "a"); d.arrow("ck", "b"); d.arrow("ck", "c")
    d.arrow("a", "f"); d.arrow("b", "f"); d.arrow("c", "f")
    d.text(455, 275, "Resuming the same run is different: fit --ckpt_path last.ckpt restores optimizer and epoch.")
    d.save("finetune")


def hub():
    d = D(1090, 190)
    d.box("ck", 10, 50, "trained checkpoint", sub="Lightning .ckpt, 144 MB", w=190, h=52)
    d.box("fo", 310, 50, "export folder", sub="4 plain files, no pickles", cls="acc", w=200, h=52)
    d.box("hub", 620, 50, "Hugging Face repo", sub="private by default", cls="acc", w=190, h=52)
    d.box("an", 920, 50, "Annotator", sub="annotate(sentences)", w=160, h=52)
    d.arrow("ck", "fo", "r", "l", label="export-model")
    d.arrow("fo", "hub", "r", "l", label="push-model")
    d.arrow("hub", "an", "r", "l", label="from_pretrained")
    d.text(545, 150, "Pin a revision (commit sha) when pulling.")
    d.save("hub")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (pipeline, embedding, sentence_encoder, attentional, masked, levenshtein, linear, soter, distill, joint,
              t5decoder, candidates, profile, silver, noise, sampling, candidates_wiring, finetune, hub):
        f()
    print("wrote", len(list(OUT.glob("*.svg"))), "diagrams")
