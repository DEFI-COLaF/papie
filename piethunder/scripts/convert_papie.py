#!/usr/bin/env python3
"""Convert a legacy PaPie ``.tar`` model into pie-thunder artifacts.

PaPie (https://github.com/emanjavacas/pie) serializes a model as a ``.tar``
archive holding gzipped JSON (label encoder, tasks, parameters, class name) and
a ``state_dict.pt``. pie-thunder instead keeps a standalone MultiLabelEncoder
JSON and a PyTorch-Lightning checkpoint. This script bridges the two for the two
production pipelines:

* token-level ``linear`` decoder (POS)
* char-level ``attentional`` decoder (lemma)

It is behaviour-preserving: the char encoder, sentence encoder, decoders and LM
heads are the same modules with the same maths, so a converted model produces
the same predictions as the original (greedy decoding for lemma).

Outputs (written next to ``--out`` / into the ``--out`` directory):

* ``<name>.mle.json``        - pie-thunder MultiLabelEncoder JSON (always)
* ``<name>.state_dict.pt``   - remapped *inner* (``PIEModel``) state_dict (always)
* ``<name>.config.json``     - model_config + tasks + include_lm (always)
* ``<name>.ckpt``            - Lightning checkpoint (only if pie-thunder, incl.
                               ``lightning``, is importable; this step also runs
                               a ``strict=True`` load that validates key coverage)

Usage::

    python -m piethunder.scripts.convert_papie model.tar --out converted/
"""

import argparse
import gzip
import io
import json
import os
import tarfile
import warnings

import torch


# --- PaPie tar helpers (mirror pie.utils) -----------------------------------

def _gunzip_json(tar, name):
    return json.loads(gzip.open(tar.extractfile(name)).read().decode().strip())


def _gunzip_text(tar, name):
    return gzip.open(tar.extractfile(name)).read().decode().strip()


def read_papie_tar(path):
    """Return (label_encoder_json, tasks, params, class_name, state_dict, settings)."""
    if not path.endswith('.tar'):
        path = path + '.tar'
    with tarfile.open(path, 'r') as tar:
        le_json = _gunzip_json(tar, 'label_encoder.zip')
        tasks = _gunzip_json(tar, 'tasks.zip')
        params = _gunzip_json(tar, 'parameters.zip')
        class_name = _gunzip_text(tar, 'class.zip')
        with io.BytesIO(tar.extractfile('state_dict.pt').read()) as buf:
            state_dict = torch.load(buf, map_location='cpu')
        settings = None
        try:
            settings = _gunzip_json(tar, 'settings.zip')
        except KeyError:
            pass
    return le_json, tasks, params, class_name, state_dict, settings


# --- Label encoder JSON: PaPie -> pie-thunder -------------------------------

def convert_mle_json(le_json, tasks, nsents=0):
    """PaPie MultiLabelEncoder JSON -> pie-thunder MultiLabelEncoder.from_dict input.

    pie-thunder's ``from_dict`` requires a few extra keys that only feed
    train/eval metric bucketing (never inference): ``nsents``,
    ``noise_strategies``, ``known_tokens``, ``ambiguous_tokens``,
    ``known_targets``. We synthesize empty/neutral values; the per-LabelEncoder
    JSON is otherwise compatible (PaPie's extra ``target``/``preprocessor`` are
    ignored by pie-thunder's ``LabelEncoder.from_json``).
    """
    def fix_le(d):
        d = dict(d)
        d.setdefault('fitted', True)
        return d

    task_names = [t['name'] for t in tasks]
    word_known = list(le_json.get('word', {}).get('known_tokens', []))
    return {
        'word': fix_le(le_json['word']),
        'char': fix_le(le_json['char']),
        'tasks': {name: fix_le(le) for name, le in le_json['tasks'].items()},
        'nsents': nsents,
        'noise_strategies': None,
        'known_tokens': word_known,
        'ambiguous_tokens': {t: [] for t in task_names},
        'known_targets': {t: [] for t in task_names},
    }


# --- Parameters: PaPie -> pie-thunder model_config --------------------------

def convert_model_config(params):
    """PaPie get_args_and_kwargs() -> (model_config, include_lm).

    PaPie args = (wemb_dim, cemb_dim, hidden_size, num_layers). Raises on any
    feature pie-thunder does not implement.
    """
    args = params['args']
    kw = params.get('kwargs', {})
    wemb_dim, cemb_dim, hidden_size, num_layers = args

    # --- reject unported features -------------------------------------------
    cemb_type = str(kw.get('cemb_type', 'RNN')).lower()
    if cemb_type != 'rnn':
        raise ValueError(
            "pie-thunder only supports cemb_type='RNN' (got {!r})".format(cemb_type))
    if kw.get('custom_cemb_cell', False):
        raise ValueError("pie-thunder does not support custom_cemb_cell=True")
    if kw.get('linear_layers', 1) and kw.get('linear_layers', 1) > 1:
        raise ValueError(
            "pie-thunder's LinearDecoder has no highway layers "
            "(linear_layers={} > 1)".format(kw.get('linear_layers')))
    scorer = str(kw.get('scorer', 'general')).lower()
    if scorer != 'general':
        raise ValueError(
            "pie-thunder's AttentionalDecoder hardcodes scorer='general' "
            "(got {!r})".format(scorer))
    if wemb_dim and str(kw.get('merge_type', 'concat')).lower() != 'concat':
        raise ValueError(
            "pie-thunder only supports merge_type='concat' for word+char "
            "embeddings (got {!r})".format(kw.get('merge_type')))

    model_config = {
        'wemb_dim': wemb_dim,
        'cemb_dim': cemb_dim,
        'cemb_layers': kw.get('cemb_layers', 1),
        'sent_layers': num_layers,          # renamed
        'sent_hidden_size': hidden_size,    # renamed
        'rnn_cell': kw.get('cell', 'LSTM'),  # renamed
        'dropout': kw.get('dropout', 0.0),
    }
    include_lm = kw.get('include_lm', True)
    return model_config, include_lm


def convert_tasks(tasks):
    """PaPie task dicts -> list of pie-thunder Task kwargs dicts.

    Rejects char-level non-attentional decoders; token-level crf is supported (CRFDecoder).
    """
    out = []
    for t in tasks:
        level = str(t.get('level', 'token')).lower()
        decoder = str(t.get('decoder', 'linear')).lower()
        if decoder == 'crf' and level != 'token':
            raise ValueError(
                "pie-thunder's CRFDecoder is token-level only (task {!r})".format(t.get('name')))
        if level == 'char' and decoder != 'attentional':
            raise ValueError(
                "pie-thunder only supports attentional char-level decoders "
                "(task {!r} uses {!r})".format(t.get('name'), decoder))
        out.append({
            'name': t['name'],
            'level': level,
            'decoder': decoder,
            'context': str(t.get('context', 'sentence')).lower(),
            'layer': t.get('layer', -1),
            'target': t.get('target', True),
        })
    return out


# --- State dict remap: PaPie -> pie-thunder inner PIEModel ------------------

def remap_state_dict(sd):
    """Remap a PaPie SimpleModel state_dict onto pie-thunder's inner PIEModel.

    Divergences handled:
    * pie-thunder re-registers the char/word embeddings under the
      ``PIEEmbedding`` wrapper, so each embedding tensor must appear twice:
      once under ``cemb.*`` and once under ``embedding.cemb_rnn.*`` (and the
      analogous ``wemb`` paths).
    * PaPie's ``wemb`` is a bare ``nn.Embedding`` (``wemb.weight``); pie-thunder
      wraps it in ``WordEmbedding`` (``wemb.wemb.weight``).
    * encoder, task decoders and the two LM heads keep identical key names.
    """
    inner = {}
    for k, v in sd.items():
        if k.startswith('wemb.'):
            rest = k[len('wemb.'):]
            inner['wemb.wemb.' + rest] = v
            inner['embedding.wemb.wemb.' + rest] = v
        elif k.startswith('cemb.'):
            rest = k[len('cemb.'):]
            inner['cemb.' + rest] = v
            inner['embedding.cemb_rnn.' + rest] = v
        elif '_decoder.projection.' in k:
            # PaPie CRFDecoder's emission layer is called `projection`; pie-thunder's CRFDecoder reuses LinearDecoder.decoder
            inner[k.replace('_decoder.projection.', '_decoder.decoder.')] = v
        else:
            inner[k] = v
    return inner


# --- Orchestration ----------------------------------------------------------

def convert(tar_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(tar_path))[0]

    le_json, tasks, params, class_name, sd, settings = read_papie_tar(tar_path)
    if class_name != 'SimpleModel':
        warnings.warn("Expected SimpleModel, got {!r}; proceeding".format(class_name))

    # PaPie serializes tasks as a {name: task_dict} mapping
    if isinstance(tasks, dict):
        tasks = list(tasks.values())

    nsents = (settings or {}).get('nsents', 0) if isinstance(settings, dict) else 0
    mle_dict = convert_mle_json(le_json, tasks, nsents=nsents)
    model_config, include_lm = convert_model_config(params)
    task_dicts = convert_tasks(tasks)
    inner_sd = remap_state_dict(sd)

    # Always-written artifacts (no lightning required)
    mle_path = os.path.join(out_dir, name + '.mle.json')
    with open(mle_path, 'w') as f:
        json.dump(mle_dict, f)
    sd_path = os.path.join(out_dir, name + '.state_dict.pt')
    torch.save(inner_sd, sd_path)
    cfg_path = os.path.join(out_dir, name + '.config.json')
    with open(cfg_path, 'w') as f:
        json.dump({'model_config': model_config,
                   'include_lm': include_lm,
                   'tasks': task_dicts}, f, indent=2)
    print("Wrote", mle_path)
    print("Wrote", sd_path)
    print("Wrote", cfg_path)

    # Validation + Lightning checkpoint (requires pie-thunder runtime)
    try:
        from piethunder.data.label_encoder import MultiLabelEncoder
        from piethunder.utils.task import Task
        from piethunder.model import PieThunder  # imports lightning
    except Exception as e:  # pragma: no cover - depends on install
        print("\n[skip] pie-thunder runtime not importable ({}: {}).".format(
            type(e).__name__, e))
        print("       MLE json + inner state_dict + config were written; run "
              "this converter where pie-thunder (incl. lightning) is installed "
              "to emit and validate the .ckpt.")
        return

    mle = MultiLabelEncoder.from_dict(mle_dict)
    tasks_dict = {t['name']: Task(**t) for t in task_dicts}
    dummy_opt = {'name': 'Adam'}
    dummy_lr = {'name': 'ReduceLROnPlateau'}
    pt = PieThunder(
        multilabelencoder=mle, tasks_dict=tasks_dict, include_lm=include_lm,
        model_config=model_config, task_scheduler_config={},
        optimizer_config=dummy_opt, lr_scheduler_config=dummy_lr)

    # strict load into the inner PIEModel -> any missing/unexpected key raises
    pt.model.load_state_dict(inner_sd, strict=True)
    print("\n[ok] strict=True load into PIEModel succeeded "
          "({} tensors).".format(len(inner_sd)))

    ckpt_path = os.path.join(out_dir, name + '.ckpt')
    import lightning as L
    ckpt = {
        'state_dict': pt.state_dict(),
        'hyper_parameters': dict(pt.hparams),
        'pytorch-lightning_version': L.__version__,
        'epoch': 0,
        'global_step': 0,
    }
    torch.save(ckpt, ckpt_path)
    # round-trip
    # the file was written a moment ago by this very script, so a full unpickle is safe
    PieThunder.load_from_checkpoint(ckpt_path, map_location='cpu', weights_only=False)
    print("[ok] wrote and round-tripped", ckpt_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tar', help='path to the legacy PaPie .tar model')
    ap.add_argument('--out', default='converted',
                    help='output directory (default: ./converted)')
    args = ap.parse_args()
    convert(args.tar, args.out)


if __name__ == '__main__':
    main()
