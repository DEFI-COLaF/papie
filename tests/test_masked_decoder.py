"""Unit tests for MaskedCharacterDecoder, plus a non-regression check that the
new <mask> plumbing in LabelEncoder leaves <mask>-less (i.e. existing
AttentionalDecoder) configs byte-for-byte unchanged."""

import torch

from piethunder.data.label_encoder import LabelEncoder
from piethunder.layers.decoders.masked import MaskedCharacterDecoder
from piethunder.utils import constants, torch_utils

WORDS = ["cantar", "amava", "dixit"]
IN_DIM = 8
HIDDEN_SIZE = 16
MAX_LEMMA_LEN = 8


def make_label_encoder(mask=True):
    le = LabelEncoder(level="char", name="lemma", eos=True, bos=True, mask=mask)
    le.add(WORDS)
    le.compute_vocab()
    return le


def make_batch(le):
    encoded = le.transform(WORDS)
    targets, lengths = torch_utils.pad_batch(encoded, le.get_pad(), return_lengths=True)
    return targets, lengths


MAX_OFF = 5


def make_decoder(le, context_dim=0, num_layers=1, num_heads=2,
                  mask_ratio=0.3, full_mask_probability=0.2, n_refinement_steps=2,
                  curriculum=False, max_off=MAX_OFF, use_length_head=True):
    # curriculum defaults off in tests: with it on, full_mask_probability only
    # takes effect after update_curriculum() runs (the constructor value is the
    # ramp *end*), which would make these unit tests non-deterministic.
    return MaskedCharacterDecoder(
        le, IN_DIM, HIDDEN_SIZE, context_dim=context_dim,
        max_lemma_len=MAX_LEMMA_LEN, num_layers=num_layers, num_heads=num_heads,
        mask_ratio=mask_ratio, full_mask_probability=full_mask_probability,
        n_refinement_steps=n_refinement_steps, curriculum=curriculum, max_off=max_off,
        use_length_head=use_length_head)


def make_enc_outs(batch=len(WORDS), max_char_len=6):
    enc_outs = torch.randn(max_char_len, batch, HIDDEN_SIZE)
    src_lengths = torch.tensor([max_char_len, max_char_len - 1, max_char_len - 2])
    return enc_outs, src_lengths


def test_requires_mask_token():
    le = make_label_encoder(mask=False)
    try:
        make_decoder(le)
    except ValueError as exc:
        assert "<mask>" in str(exc)
    else:
        raise AssertionError("Expected ValueError when label_encoder lacks <mask>")


def test_forward_logits_shape():
    le = make_label_encoder()
    dec = make_decoder(le)
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()

    logits = dec(targets, lengths, enc_outs, src_lengths)

    assert logits.shape == (MAX_LEMMA_LEN, len(WORDS), len(le))


def test_loss_is_finite_across_seeds():
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()

    for seed in range(5):
        torch.manual_seed(seed)
        dec = make_decoder(le)
        logits = dec(targets, lengths, enc_outs, src_lengths)
        loss = dec.loss(logits, targets)
        assert torch.isfinite(loss), f"non-finite loss at seed={seed}"


def test_loss_finite_with_low_mask_ratio_edge_case():
    # Very low mask_ratio makes "zero masked positions" likely without the
    # force-mask-at-least-one safeguard; run many seeds to exercise it.
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()

    for seed in range(20):
        torch.manual_seed(seed)
        dec = make_decoder(le, mask_ratio=0.01, full_mask_probability=0.0)
        logits = dec(targets, lengths, enc_outs, src_lengths)
        loss = dec.loss(logits, targets)
        assert torch.isfinite(loss), f"non-finite loss at seed={seed}"
        assert dec._last_mask_positions.any(dim=0).all(), \
            "every word must have at least one masked position"


def test_mask_ratio_empirical_behavior():
    le = make_label_encoder()
    _, lengths = make_batch(le)
    dec = make_decoder(le, mask_ratio=0.3, full_mask_probability=0.0)

    valid = dec._valid_mask(lengths)
    n_valid = valid.sum().item()

    torch.manual_seed(0)
    n_masked = 0
    trials = 300
    for _ in range(trials):
        mask, _ = dec._sample_mask_positions(lengths)
        n_masked += (mask & valid).sum().item()

    empirical_ratio = n_masked / (n_valid * trials)
    assert abs(empirical_ratio - 0.3) < 0.1


def test_full_mask_probability_masks_every_slot():
    # A full-mask draw must mask every slot (valid span *and* pad tail), not
    # just the valid span -- masking only the valid span would leave the pad
    # tail visibly un-masked, leaking the true lemma length to the model
    # during training in a way that's unavailable at inference.
    le = make_label_encoder()
    _, lengths = make_batch(le)
    dec = make_decoder(le, mask_ratio=0.3, full_mask_probability=1.0)

    for _ in range(10):
        mask, full_mask_draw = dec._sample_mask_positions(lengths)
        assert mask.all()
        assert full_mask_draw.all()


def test_loss_handles_all_full_mask_draws():
    # full_mask_probability=1.0 means every word's "partial" group is empty;
    # loss() must fall back to the full-mask group alone, not crash/NaN.
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()
    dec = make_decoder(le, mask_ratio=0.3, full_mask_probability=1.0)

    logits = dec(targets, lengths, enc_outs, src_lengths)
    loss = dec.loss(logits, targets)
    assert torch.isfinite(loss)


def test_loss_handles_all_partial_mask_draws():
    # full_mask_probability=0.0 means every word's "full mask" group is
    # empty; loss() must fall back to the partial group alone.
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()
    dec = make_decoder(le, mask_ratio=0.3, full_mask_probability=0.0)

    logits = dec(targets, lengths, enc_outs, src_lengths)
    loss = dec.loss(logits, targets)
    assert torch.isfinite(loss)


def test_loss_balances_full_and_partial_mask_groups():
    # With both regimes present, the token CE must weight full-mask 0.7 and
    # partial-mask 0.3 (full-mask matches inference, so it dominates). The CE is
    # gathered over only the masked positions, with no ignore_index (so masked
    # <pad> targets train termination). Disable the length term to isolate the
    # token CE. Mask/draw deterministically to make this exact.
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()

    dec = make_decoder(le, mask_ratio=0.3, full_mask_probability=0.5)
    logits = dec(targets, lengths, enc_outs, src_lengths)

    full_draw = torch.tensor([True, False, True])
    mask_positions = dec._valid_mask(lengths.clamp(max=MAX_LEMMA_LEN))
    dec._last_full_mask_draw = full_draw
    dec._last_mask_positions = mask_positions
    dec._last_length_logits = None  # isolate token CE

    combined = dec.loss(logits, targets)

    padded = dec._pad_or_truncate(targets)

    def group_ce(col_mask):
        pos = mask_positions[:, col_mask]
        return torch.nn.functional.cross_entropy(
            logits[:, col_mask][pos], padded[:, col_mask][pos],
            weight=dec.nll_weight, reduction="mean",
            label_smoothing=dec.label_smoothing)

    expected = 0.7 * group_ce(full_draw) + 0.3 * group_ce(~full_draw)
    assert torch.isclose(combined, expected, atol=1e-5)


def test_full_mask_loss_supervises_pad_tail():
    # Regression for the original bug: in the full-mask regime the masked-
    # position targets must include <pad> (the tail past <eos>), and <pad> must
    # carry nonzero gradient weight -- otherwise termination is never learned.
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()
    dec = make_decoder(le, full_mask_probability=1.0)

    pad = le.get_pad()
    assert dec.nll_weight[pad].item() > 0.0  # down-weighted, not zeroed

    logits = dec(targets, lengths, enc_outs, src_lengths)
    sel_targets = dec._pad_or_truncate(targets)[dec._last_mask_positions]
    assert (sel_targets == pad).any(), "full-mask must expose <pad> tail targets"

    # gradient actually flows to the <pad> output class
    dec._last_length_logits = None
    dec.loss(logits, targets).backward()
    assert dec.proj.bias.grad[pad].abs().item() > 0.0


def test_length_head_shape_and_loss():
    le = make_label_encoder()
    dec = make_decoder(le)
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()

    length_logits = dec._predict_lengths(enc_outs, src_lengths)
    assert length_logits.shape == (len(WORDS), 2 * MAX_OFF + 1)

    loss = dec.length_loss(length_logits, lengths, src_lengths)
    assert torch.isfinite(loss)


def test_predict_max_respects_predicted_length():
    # The length head sizes the slate: no hypothesis may be longer than its
    # predicted length, and the frozen pad tail must never be re-masked.
    le = make_label_encoder()
    dec = make_decoder(le, n_refinement_steps=3)
    dec.eval()
    enc_outs, src_lengths = make_enc_outs()

    length_logits = dec._predict_lengths(enc_outs, src_lengths)
    offset = length_logits.argmax(-1) - dec.max_off
    pred_len = (src_lengths + offset).clamp(1, MAX_LEMMA_LEN)

    hyps, _ = dec.predict_max(enc_outs, src_lengths)
    for hyp, n in zip(hyps, pred_len.tolist()):
        # stringify strips <bos>/truncates at <eos>, so <= predicted slot count
        assert len(hyp) <= n


def test_remask_keeps_frozen_tail_and_picks_lowest():
    le = make_label_encoder()
    dec = make_decoder(le)
    mask_id = le.get_mask()

    L, batch = MAX_LEMMA_LEN, 1
    valid = torch.zeros(L, batch, dtype=torch.bool)
    valid[:4, 0] = True  # 4 active slots, rest frozen
    tokens = torch.full((L, batch), le.get_pad(), dtype=torch.int64)
    tokens[valid] = 7  # arbitrary non-mask predicted token
    confidences = torch.zeros(L, batch)
    confidences[:4, 0] = torch.tensor([0.1, 0.9, 0.2, 0.8])

    # ratio 0.5 of 4 valid -> remask the 2 lowest-confidence valid slots (0, 2)
    out = dec._remask_lowest_confidence(tokens, confidences, valid, 0.5, mask_id)
    assert out[0, 0] == mask_id and out[2, 0] == mask_id
    assert out[1, 0] != mask_id and out[3, 0] != mask_id
    assert (out[4:, 0] == le.get_pad()).all()  # frozen tail untouched


def test_curriculum_ramps_full_mask_and_length_weight():
    le = make_label_encoder()
    dec = make_decoder(le, curriculum=True, full_mask_probability=0.5)
    dec.full_mask_start = 0.0
    dec.length_weight, dec.length_weight_end = 1.0, 0.3

    dec.update_curriculum(0.0)
    assert dec._full_mask_p == 0.0 and dec._length_w == 1.0
    dec.update_curriculum(1.0)
    assert abs(dec._full_mask_p - 0.5) < 1e-6 and abs(dec._length_w - 0.3) < 1e-6


def test_label_smoothing_changes_loss_value():
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()

    torch.manual_seed(0)
    dec_smooth = make_decoder(le)
    dec_smooth.label_smoothing = 0.3
    logits = dec_smooth(targets, lengths, enc_outs, src_lengths)
    loss_smooth = dec_smooth.loss(logits, targets)

    dec_smooth.label_smoothing = 0.0
    loss_unsmoothed = dec_smooth.loss(logits, targets)

    assert not torch.isclose(loss_smooth, loss_unsmoothed)


def test_predict_max_smoke():
    le = make_label_encoder()
    dec = make_decoder(le, n_refinement_steps=3)
    enc_outs, src_lengths = make_enc_outs()

    hyps, scores = dec.predict_max(enc_outs, src_lengths)

    assert len(hyps) == len(WORDS)
    assert len(scores) == len(WORDS)
    assert all(isinstance(s, float) for s in scores)
    assert all(isinstance(h, list) for h in hyps)


def test_source_term_aligns_by_index_and_pads():
    le = make_label_encoder()
    dec = make_decoder(le)
    enc_outs, src_lengths = make_enc_outs(max_char_len=6)
    src_len, batch, _ = enc_outs.shape

    # L > src_len: positions past src_len must be exactly zero (the zero-pad,
    # scaled by the gate, is zero regardless of gate value).
    term_long = dec._source_term(enc_outs, src_len + 3)
    assert term_long.shape == (src_len + 3, len(WORDS), IN_DIM)
    assert torch.allclose(term_long[src_len:], torch.zeros_like(term_long[src_len:]))

    # L < src_len: truncates to the first L source positions.
    term_short = dec._source_term(enc_outs, src_len - 2)
    assert term_short.shape == (src_len - 2, len(WORDS), IN_DIM)


def test_source_gate_changes_output():
    le = make_label_encoder()
    dec = make_decoder(le)
    dec.eval()

    targets, lengths = make_batch(le)
    targets = dec._pad_or_truncate(targets)
    enc_outs, src_lengths = make_enc_outs()
    tgt_key_padding_mask = ~dec._valid_mask(lengths.clamp(max=MAX_LEMMA_LEN)).t()
    memory_key_padding_mask = ~torch_utils.make_length_mask(src_lengths)

    with torch.no_grad():
        logits_open = dec._decode(targets, enc_outs, tgt_key_padding_mask,
                                  memory_key_padding_mask)

        dec.source_gate.data.fill_(-100.0)  # sigmoid(-100) ~= 0
        logits_closed = dec._decode(targets, enc_outs, tgt_key_padding_mask,
                                    memory_key_padding_mask)

    assert not torch.allclose(logits_open, logits_closed)


def test_decode_without_source_term_matches_gate_zero():
    le = make_label_encoder()
    dec = make_decoder(le)
    dec.eval()
    dec.source_gate.data.fill_(-100.0)  # sigmoid(-100) ~= 0

    targets, lengths = make_batch(le)
    targets = dec._pad_or_truncate(targets)
    enc_outs, src_lengths = make_enc_outs()
    tgt_key_padding_mask = ~dec._valid_mask(lengths.clamp(max=MAX_LEMMA_LEN)).t()
    memory_key_padding_mask = ~torch_utils.make_length_mask(src_lengths)

    with torch.no_grad():
        logits_gated = dec._decode(targets, enc_outs, tgt_key_padding_mask,
                                   memory_key_padding_mask)

        # Reproduce _decode's body but skip the source term entirely.
        L, batch = targets.shape
        pos_ids = torch.arange(L).unsqueeze(1).expand(L, batch)
        slot_repr = dec.embs(targets) + dec.pos_embs(pos_ids)
        slot_repr = dec.input_proj(slot_repr)
        dec_out = dec.transformer(
            slot_repr, enc_outs,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask)
        logits_no_term = dec.proj(dec_out)

    assert torch.allclose(logits_gated, logits_no_term, atol=1e-5)


def test_context_injection_changes_output():
    le = make_label_encoder()
    dec = make_decoder(le, context_dim=4)
    dec.eval()

    targets, lengths = make_batch(le)
    targets = dec._pad_or_truncate(targets)
    enc_outs, src_lengths = make_enc_outs()

    tgt_key_padding_mask = ~dec._valid_mask(lengths.clamp(max=MAX_LEMMA_LEN)).t()
    memory_key_padding_mask = ~torch_utils.make_length_mask(src_lengths)

    context_a = torch.randn(len(WORDS), 4)
    context_b = torch.randn(len(WORDS), 4)

    with torch.no_grad():
        logits_a = dec._decode(targets, enc_outs, tgt_key_padding_mask,
                               memory_key_padding_mask, context=context_a)
        logits_b = dec._decode(targets, enc_outs, tgt_key_padding_mask,
                               memory_key_padding_mask, context=context_b)

    assert not torch.allclose(logits_a, logits_b)


def test_mask_token_roundtrip_through_json():
    le = make_label_encoder()
    assert le.get_mask() is not None
    assert constants.MASK in le.reserved

    obj = le.jsonify()
    assert obj["mask"] == constants.MASK

    le2 = LabelEncoder.from_json(obj)
    assert le2.mask == constants.MASK
    assert le2.get_mask() == le.get_mask()


# -- ablation: length head disabled (pad/eos-only termination) --

def test_no_length_head_skips_length_loss():
    le = make_label_encoder()
    dec = make_decoder(le, use_length_head=False)
    assert dec.length_head is None

    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()
    logits = dec(targets, lengths, enc_outs, src_lengths)
    assert dec._last_length_logits is None  # no length term in the loss
    loss = dec.loss(logits, targets)
    assert torch.isfinite(loss)


def test_no_length_head_predicts_full_width_and_terminates():
    le = make_label_encoder()
    dec = make_decoder(le, use_length_head=False)
    dec.eval()
    enc_outs, src_lengths = make_enc_outs()
    with torch.no_grad():
        hyps, scores = dec.predict_max(enc_outs, src_lengths)
    assert len(hyps) == len(WORDS)
    assert len(scores) == len(WORDS)
    # stringify returns a token list, truncated at <eos>/<pad> -> never longer
    # than the full slate
    assert all(len(h) <= MAX_LEMMA_LEN for h in hyps)


# -- copy-init (source-seeded round 0) --

def test_copy_init_forward_and_predict():
    le = make_label_encoder()
    dec = MaskedCharacterDecoder(
        le, IN_DIM, HIDDEN_SIZE, max_lemma_len=MAX_LEMMA_LEN, num_layers=1,
        num_heads=2, n_refinement_steps=2, curriculum=False, max_off=MAX_OFF,
        copy_init=True, copy_init_prob=1.0)
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()
    source_ids = torch.randint(0, len(le), (enc_outs.size(0), len(WORDS)))

    logits = dec(targets, lengths, enc_outs, src_lengths, source_ids=source_ids)
    assert torch.isfinite(dec.loss(logits, targets))

    dec.eval()
    with torch.no_grad():
        hyps, scores = dec.predict_max(enc_outs, src_lengths, source_ids=source_ids)
    assert len(hyps) == len(WORDS)


def test_copy_init_without_source_ids_falls_back_to_mask():
    # copy_init on but no source_ids -> must not crash; behaves like mask seed.
    le = make_label_encoder()
    dec = MaskedCharacterDecoder(
        le, IN_DIM, HIDDEN_SIZE, max_lemma_len=MAX_LEMMA_LEN, num_layers=1,
        num_heads=2, n_refinement_steps=2, curriculum=False, max_off=MAX_OFF,
        copy_init=True)
    dec.eval()
    enc_outs, src_lengths = make_enc_outs()
    with torch.no_grad():
        hyps, _ = dec.predict_max(enc_outs, src_lengths)
    assert len(hyps) == len(WORDS)


# -- length-beam reranking --

def test_length_beam_one_matches_no_beam():
    le = make_label_encoder()
    torch.manual_seed(0)
    dec = make_decoder(le, n_refinement_steps=2)
    dec.eval()
    enc_outs, src_lengths = make_enc_outs()
    with torch.no_grad():
        base, _ = dec.predict_max(enc_outs, src_lengths)
    dec.length_beam = 1
    with torch.no_grad():
        again, _ = dec.predict_max(enc_outs, src_lengths)
    assert base == again  # beam=1 is exactly the single argmax-length path


def test_length_beam_k_runs_and_clamps():
    le = make_label_encoder()
    dec = make_decoder(le, n_refinement_steps=2)
    dec.length_beam = 999  # clamped to n_length_classes internally
    dec.eval()
    enc_outs, src_lengths = make_enc_outs()
    with torch.no_grad():
        hyps, scores = dec.predict_max(enc_outs, src_lengths)
    assert len(hyps) == len(WORDS) and len(scores) == len(WORDS)


# -- non-regression: existing <mask>-less (attentional) configs unaffected --

def test_label_encoder_without_mask_is_unaffected():
    le = make_label_encoder(mask=False)

    assert le.get_mask() is None
    assert constants.MASK not in le.reserved

    # 1 <unk> + <eos> + <pad> + <bos> + actual chars
    n_chars = len(set("".join(WORDS)))
    assert len(le) == 4 + n_chars

    obj = le.jsonify()
    assert obj["mask"] is None

    le2 = LabelEncoder.from_json(obj)
    assert le2.mask is None
    assert le == le2
