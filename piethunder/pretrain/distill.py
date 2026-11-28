"""Feature distillation of a tiny soter-style student encoder from a frozen T5 teacher.

Both models see the same NFD byte sequence of each word; the loss is applied on the
aligned per-byte states of every word's target form. Run with::

    python -m piethunder.cli distill-embeddings -c configs/distill_soter.yaml [--key value ...]

The student checkpoint (``student.pt`` = encoder ``state_dict``; ``student.json`` =
its settings) loads into ``SoterEmbedding(soter_init='checkpoint', checkpoint=...)``.
"""

import argparse
import json
import os
import random
import time
import unicodedata

import torch
import torch.nn.functional as F
from torch import nn

from piethunder.data.label_encoder import LabelEncoder
from piethunder.layers.decoders.t5 import T5LemmaDecoder
from piethunder.layers.soter import SoterEmbedding
from piethunder.pretrain.data import PlainTextMixture, batched, iter_parquet_sentences
from piethunder.pretrain.teacher import TeacherEncoder, span_index

DEFAULTS = dict(
    teacher_model_name="comma-project/normalization-byt5-small",
    teacher_layers=[12],            # hidden_states indices (0=emb, 12=final for byt5-small enc)
    teacher_normalization="NFD",
    data_train="~/.cache/huggingface/hub/datasets--comma-project--pen-alignment-pairs/snapshots/*/data/train-*.parquet",
    data_val="~/.cache/huggingface/hub/datasets--comma-project--pen-alignment-pairs/snapshots/*/data/validation-*.parquet",
    text_field="target", lang=None, max_words=24,
    # If set, replaces the parquet data above: weighted plain-text corpora, e.g.
    # [{glob: "dir/*.txt", weight: 0.7, exclude: [CEMA]}, {glob: "dir/CEMA-latin.txt", weight: 0.3}]
    corpora=None, val_fraction=0.02,
    t5_config=dict(d_model=128, d_kv=32, d_ff=512, num_layers=3, num_heads=4),
    normalization="NFD", space_letters=True, context_window=8,
    encode_chunk_size=512,
    student_output_dim=256,         # Linear+LayerNorm head after the encoder (decoder memory space)
    # Joint infilling: also train a small T5 decoder to refill a masked word from its context
    # (prompt with the word removed). Needs no teacher; shares the encoder with the feature loss.
    decoder_infill=False, lambda_fill=1.0, fill_words=192,
    decoder_cfg=dict(d_model=128, d_kv=32, d_ff=512, num_layers=3, num_heads=4, dropout=0.1),
    loss="cosine",                  # cosine | mse
    lambda_feat=1.0, lambda_rel=0.0,
    batch_size=8, lr=5e-4, weight_decay=0.01, warmup_steps=500,
    max_steps=20000, eval_every=1000, val_sentences=300, log_every=50,
    shuffle_buffer=2000, grad_clip=1.0, seed=0, out_dir="models/distill_soter",
    device="cuda", amp=True,
)


def feature_loss(pred, target, kind):
    if kind == "cosine":
        return (1 - F.cosine_similarity(pred, target, dim=-1)).mean()
    if kind == "mse":
        return F.mse_loss(pred, target)
    raise ValueError(f"unknown loss {kind!r}")


def relational_loss(s, t, word_ids):
    """MSE between within-word cosine Gram matrices (dimension-agnostic)."""
    s, t = F.normalize(s, dim=-1), F.normalize(t, dim=-1)
    same = (word_ids[:, None] == word_ids[None, :]).float()
    diff = ((s @ s.T) - (t @ t.T)) ** 2 * same
    return diff.sum() / same.sum()


class Distiller(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg["normalization"] != cfg["teacher_normalization"]:
            raise ValueError(
                "student and teacher normalisation must be equal for byte-level alignment "
                f"({cfg['normalization']} != {cfg['teacher_normalization']})")
        self.cfg = cfg
        self.student = SoterEmbedding(
            t5_config=cfg["t5_config"], soter_init="scratch", freeze=False,
            output_dim=cfg["student_output_dim"], normalization=cfg["normalization"],
            space_letters=cfg["space_letters"], context_window=cfg["context_window"],
            encode_chunk_size=cfg["encode_chunk_size"])
        self.teacher = TeacherEncoder(cfg["teacher_model_name"], cfg["device"])
        self.layers = list(cfg["teacher_layers"])
        d_s, d_t = self.student.hidden_size, self.teacher.hidden_size
        self.heads = nn.ModuleDict({str(l): nn.Linear(d_s, d_t) for l in self.layers})
        self.decoder = None
        if cfg["decoder_infill"]:
            # same label-encoder settings as a byte-encoded lemma task with eos+bos (no mask),
            # so decoder.pt transfers to `decoder: t5` lemma tasks (checked on load)
            self.le = LabelEncoder(level="char", encoding="byte", eos=True, bos=True)
            self.le.compute_vocab()
            self.decoder = T5LemmaDecoder(self.le, memory_dim=cfg["student_output_dim"], **cfg["decoder_cfg"])

    def _fill_batch(self, sentences, rng):
        """Sample words to infill; returns (memory, mem_lengths, targets (T, N), lengths, golds)."""
        dev = next(self.student.parameters()).device
        pairs = [(si, wi) for si, sent in enumerate(sentences) for wi in range(len(sent))]
        if len(pairs) > self.cfg["fill_words"]:
            pairs = rng.sample(pairs, self.cfg["fill_words"])
        memory, mlens, golds = self.student.encode_masked(sentences, pairs, dev)
        seqs = [[self.le.get_bos()] + [self.le.table[chr(b)] for b in g.encode("utf-8")]
                + [self.le.get_eos()] for g in golds]
        T = max(map(len, seqs))
        cpu = torch.full((T, len(seqs)), self.le.get_pad(), dtype=torch.int64)
        for k, sq in enumerate(seqs):  # pad on the CPU, upload once
            cpu[:len(sq), k] = torch.tensor(sq)
        lens = torch.tensor([len(sq) for sq in seqs])
        return memory, mlens, cpu.to(dev), lens.to(dev), golds

    def infill_loss(self, sentences, rng):
        memory, mlens, targets, lens, _ = self._fill_batch(sentences, rng)
        logits = self.decoder(targets, lens, memory, mlens)
        loss = self.decoder.loss(logits, targets)
        gold = targets[1:]
        valid = gold != self.le.get_pad()
        acc = ((logits.argmax(-1) == gold) & valid).sum().float() / valid.sum()
        return loss, float(acc)

    @torch.no_grad()
    def fill_exact(self, sentences, rng):
        """Greedy exact-match of the refilled word (the real infilling metric)."""
        memory, mlens, _, _, golds = self._fill_batch(sentences, rng)
        hyps, _ = self.decoder.predict_max(memory, mlens)
        ok = sum("".join(h) == g for h, g in zip(hyps, golds))  # stringify() already decodes bytes
        return ok, len(golds)

    def forward(self, sentences, rng=None):
        # normalise once so student and teacher see identical bytes
        nf = self.cfg["normalization"]
        sentences = [[unicodedata.normalize(nf, w) for w in sent] for sent in sentences]
        dev = next(self.student.parameters()).device
        hidden, _, spans = self.student.encode_words(sentences, dev)
        sp = torch.tensor(spans, device=dev)  # (W, 2): target span in each word's prompt
        word_ids, _, pos = span_index(torch.arange(len(spans), device=dev), sp[:, 0], sp[:, 1])
        s = hidden[word_ids, pos]  # one gather for every word's target-span states
        targets = self.teacher.word_states(sentences, self.layers)
        assert s.size(0) == targets[self.layers[0]].size(0), "student/teacher byte spans misaligned"
        feat, rel, cos = 0.0, 0.0, 0.0
        for l in self.layers:
            p, t = self.heads[str(l)](s.float()), targets[l].to(dev)
            feat = feat + feature_loss(p, t, self.cfg["loss"])
            cos = cos + F.cosine_similarity(p, t, dim=-1).mean().detach()
            if self.cfg["lambda_rel"] > 0:
                rel = rel + relational_loss(s.float(), t, word_ids)
        n = len(self.layers)
        loss = self.cfg["lambda_feat"] * feat / n + self.cfg["lambda_rel"] * rel / n
        metrics = {"cos": float(cos) / n, "feat": float(feat) / n}
        if self.decoder is not None:
            fl, facc = self.infill_loss(sentences, rng or random.Random(0))
            loss = loss + self.cfg["lambda_fill"] * fl
            metrics.update(fill=float(fl), fill_acc=facc)
        return loss, metrics


def sentence_stream(cfg, split, epoch=0):
    """Sentences for ``split`` ('train' | 'val')."""
    if cfg["corpora"]:
        mix = PlainTextMixture(cfg["corpora"], cfg["normalization"], cfg["max_words"],
                               val_fraction=cfg["val_fraction"],
                               seed=(cfg["seed"] + 1 + epoch) if split == "train" else 12345)
        return mix.stream(split, None if split == "train" else cfg["val_sentences"])
    if split == "val":
        return iter_parquet_sentences(os.path.expanduser(cfg["data_val"]), cfg["text_field"],
                                      cfg["normalization"], cfg["max_words"], cfg["lang"])
    return iter_parquet_sentences(os.path.expanduser(cfg["data_train"]), cfg["text_field"],
                                  cfg["normalization"], cfg["max_words"], cfg["lang"],
                                  shuffle_files=True, seed=cfg["seed"] + epoch)


@torch.no_grad()
def evaluate(model, cfg):
    """Returns ``(val_loss, val_cos, extras)``; extras has ``fill_exact`` with infilling."""
    model.eval()
    rng = random.Random(0)
    tot, cos, n, ok, tot_fill = 0.0, 0.0, 0, 0, 0
    for batch in batched(sentence_stream(cfg, "val"), cfg["batch_size"]):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
            loss, m = model(batch, rng)
            if model.decoder is not None:
                o, t = model.fill_exact(batch, rng)
                ok, tot_fill = ok + o, tot_fill + t
        tot, cos, n = tot + float(loss) * len(batch), cos + m["cos"] * len(batch), n + len(batch)
        if n >= cfg["val_sentences"]:
            break
    model.train()
    extras = {"fill_exact": ok / tot_fill} if tot_fill else {}
    return tot / n, cos / n, extras


def save_student(model, cfg, path_dir, tag="student"):
    """``<tag>.pt`` = encoder state_dict (loads into ``SoterEmbedding(soter_init='checkpoint')``);
    ``<tag>_head.pt`` = its Linear+LayerNorm head (``head_checkpoint``); ``<tag>_decoder.pt`` =
    the infilling-pretrained T5 decoder (``t5_checkpoint`` of a ``decoder: t5`` task)."""
    os.makedirs(path_dir, exist_ok=True)
    torch.save(model.student.encoder.state_dict(), os.path.join(path_dir, f"{tag}.pt"))
    torch.save(model.student.head_state_dict(), os.path.join(path_dir, f"{tag}_head.pt"))
    if model.decoder is not None:
        model.decoder.save(os.path.join(path_dir, f"{tag}_decoder.pt"))
    with open(os.path.join(path_dir, f"{tag}.json"), "w") as f:
        json.dump({k: cfg[k] for k in ("t5_config", "normalization", "space_letters", "context_window",
                                       "teacher_model_name", "teacher_layers", "loss",
                                       "student_output_dim", "decoder_infill", "decoder_cfg")}, f, indent=2)


def train(cfg):
    torch.manual_seed(cfg["seed"])
    model = Distiller(cfg).to(cfg["device"])
    model.teacher.model.to(cfg["device"])
    params = list(model.student.parameters()) + list(model.heads.parameters())
    if model.decoder is not None:
        params += list(model.decoder.parameters())
    rng = random.Random(cfg["seed"])
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, cfg["warmup_steps"])))
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(cfg["out_dir"], "tb"))
    except Exception:
        tb = None

    step, best, t0 = 0, float("inf"), time.time()
    model.train()
    epoch = 0
    while step < cfg["max_steps"]:
        it = sentence_stream(cfg, "train", epoch)
        for batch in batched(it, cfg["batch_size"], cfg["shuffle_buffer"], cfg["seed"] + epoch):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
                loss, m = model(batch, rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            if step % cfg["log_every"] == 0:
                fill = f" fill {m['fill']:.3f} acc {m['fill_acc']:.3f}" if "fill" in m else ""
                print(f"step {step} loss {float(loss):.4f} cos {m['cos']:.4f}{fill} "
                      f"({(time.time() - t0) / step:.2f}s/step)", flush=True)
                if tb:
                    tb.add_scalar("train/loss", float(loss), step)
                    tb.add_scalar("train/cos", m["cos"], step)
                    for k in ("fill", "fill_acc"):
                        if k in m:
                            tb.add_scalar(f"train/{k}", m[k], step)
            if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
                vloss, vcos, extra = evaluate(model, cfg)
                fx = f" val_fill_exact {extra['fill_exact']:.4f}" if extra else ""
                print(f"== step {step} val_loss {vloss:.4f} val_cos {vcos:.4f}{fx}", flush=True)
                if tb:
                    tb.add_scalar("val/loss", vloss, step)
                    tb.add_scalar("val/cos", vcos, step)
                    for k, v in extra.items():
                        tb.add_scalar(f"val/{k}", v, step)
                save_student(model, cfg, cfg["out_dir"], "last")
                if vloss < best:
                    best = vloss
                    save_student(model, cfg, cfg["out_dir"], "student")
            if step >= cfg["max_steps"]:
                break
        epoch += 1
    return best


def load_config(argv):
    import yaml
    p = argparse.ArgumentParser(prog="distill-embeddings")
    p.add_argument("-c", "--config", help="YAML file overriding the defaults")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override single keys (value parsed as YAML), e.g. teacher_layers=[8]")
    args = p.parse_args(argv)
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    if args.config:
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f) or {})
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"unknown option {k!r}")
        cfg[k] = yaml.safe_load(v)
    return cfg


def main(argv=None):
    cfg = load_config(argv)
    best = train(cfg)
    print(f"best val loss {best:.4f}; student saved in {cfg['out_dir']}/student.pt")
