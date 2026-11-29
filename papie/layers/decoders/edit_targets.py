"""Levenshtein alignment -> per-source-position edit targets.

Given a source surface form and a gold lemma (both as id sequences in the *same*
lemma vocabulary), an edit-distance backtrace yields, for every source position,
one of COPY / DELETE / REPLACE (with the replacement char) plus the run of
characters inserted in the gap *after* it. Insertions occurring before the first
source char are attached to a leading sentinel position (index 0), so the decoder
can represent prefix insertions. These targets supervise the fully-parallel
``LevenshteinDecoder``.
"""

from collections import defaultdict

import torch


COPY, DELETE, REPLACE = 0, 1, 2
IGNORE = -100  # cross-entropy ignore_index for non-applicable positions


def _align_ops(src, tgt):
    """Edit-distance backtrace between id lists ``src`` and ``tgt``. Returns the
    ordered op list of ``('match'|'sub', i, j)`` / ``('del', i, None)`` /
    ``('ins', None, j)`` where ``i`` indexes ``src`` and ``j`` indexes ``tgt``."""
    n, m = len(src), len(tgt)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        si = src[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if si == tgt[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and \
                dp[i][j] == dp[i - 1][j - 1] + (0 if src[i - 1] == tgt[j - 1] else 1):
            ops.append(('match' if src[i - 1] == tgt[j - 1] else 'sub', i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(('del', i - 1, None))
            i -= 1
        else:
            ops.append(('ins', None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def _fill_pos(action_t, replace_t, insert_t, pos, b, act, rep, ins, pad, K):
    action_t[pos, b] = act
    if act == REPLACE and rep is not None:
        replace_t[pos, b] = rep
    ins = ins[:K]
    for k in range(K):
        if k < len(ins):
            insert_t[pos, b, k] = ins[k]
        elif k == len(ins):
            insert_t[pos, b, k] = pad  # explicit "stop inserting" target
        else:
            break  # remaining slots stay IGNORE


def build_edit_targets(source_ids, src_lengths, gold_ids, bos, eos, pad,
                       max_insert_len):
    """Build ``(action_targets, replace_targets, insert_targets)`` for the batch.

    Parameters
    ===========
    source_ids : tensor(S, B) lemma-vocab ids of the source chars (no specials).
    src_lengths : tensor(B,) valid source length per word.
    gold_ids : tensor(T, B) gold lemma ids (with <bos>/<eos>/<pad>; stripped here).
    bos, eos, pad : int reserved ids.
    max_insert_len : int K, max insertions scored per gap.

    Returns
    =======
    action_targets : tensor(S+1, B)         in {COPY, DELETE, REPLACE} or IGNORE
    replace_targets : tensor(S+1, B)         char id on REPLACE positions else IGNORE
    insert_targets : tensor(S+1, B, K)       inserted ids then a <pad> stop, else IGNORE

    Row 0 is the leading sentinel (prefix insertions; action forced to DELETE).
    """
    S, B = source_ids.shape
    Splus, K = S + 1, max_insert_len

    action_t = torch.full((Splus, B), IGNORE, dtype=torch.long)
    replace_t = torch.full((Splus, B), IGNORE, dtype=torch.long)
    insert_t = torch.full((Splus, B, K), IGNORE, dtype=torch.long)

    src_cpu = source_ids.t().tolist()   # B x S
    gold_cpu = gold_ids.t().tolist()    # B x T
    srclen_cpu = src_lengths.tolist()
    specials = {bos, eos, pad}

    for b in range(B):
        n = int(srclen_cpu[b])
        src = src_cpu[b][:n]
        tgt = [t for t in gold_cpu[b] if t not in specials]
        ops = _align_ops(src, tgt)

        action, replace, ins_after = {}, {}, defaultdict(list)
        anchor = -1  # last consumed source pos; -1 == leading sentinel gap
        for op, i, j in ops:
            if op == 'match':
                action[i] = COPY
                anchor = i
            elif op == 'sub':
                action[i] = REPLACE
                replace[i] = tgt[j]
                anchor = i
            elif op == 'del':
                action[i] = DELETE
                anchor = i
            else:  # insert
                ins_after[anchor].append(tgt[j])

        # sentinel (prefix) position
        _fill_pos(action_t, replace_t, insert_t, 0, b,
                  DELETE, None, ins_after.get(-1, []), pad, K)
        # one decoder position per source char (shifted by the sentinel)
        for i in range(n):
            _fill_pos(action_t, replace_t, insert_t, i + 1, b,
                      action.get(i, COPY), replace.get(i),
                      ins_after.get(i, []), pad, K)

    device = source_ids.device
    return action_t.to(device), replace_t.to(device), insert_t.to(device)
