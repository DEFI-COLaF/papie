from collections import Counter, defaultdict


def split_known_unk_amb(preds, trues, tokens, known_tokens, amb_tokens, known_targets=None):
    """
    Splits lists of predictions and true labels into subsets with known/unknown/ambiguous tokens.

    Adapted from pie.models.scorer.Scorer.get_scores()

    :param preds: list
    :param trues: list
    :param tokens: list of batch raw tokens associated
    :param known_tokens: subset of tokens that are present in the training data
    :param amb_tokens: subset of tokens that are present in the training data with multiple task labels
    :param known_targets: list of target values that are present in the training data (e.g. lemmas).
        Optional, only in case of character-level decoding (?)

    :return: list of tuples:
    - (knw_preds, knw_trues)
    - (unk_preds, unk_trues)
    - (amb_preds, amb_trues)
    - /optional/ (unk_trg_preds, unk_trg_trues)
    """
    # TODO Move this function somewhere else ?
    knw_preds, unk_preds, amb_preds = [], [], []
    knw_trues, unk_trues, amb_trues = [], [], []
    if known_targets:  # token-level encoding doesn't have unknown targets (only OOV)
        unk_trg_preds, unk_trg_trues = [], []

    for true, pred, token in zip(trues, preds, tokens):
        if token in known_tokens:
            knw_preds.append(pred)
            knw_trues.append(true)
        else:
            unk_preds.append(pred)
            unk_trues.append(true)
        if token in amb_tokens:
            amb_preds.append(pred)
            amb_trues.append(true)
        if known_targets and true not in known_targets:
            unk_trg_preds.append(pred)
            unk_trg_trues.append(true)

    return_tuples = [(knw_preds, knw_trues), (unk_preds, unk_trues), (amb_preds, amb_trues)]

    if known_targets is not None:
        return_tuples.append((unk_trg_preds, unk_trg_trues))

    return return_tuples
