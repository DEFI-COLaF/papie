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


def make_decoder(le, context_dim=0, num_layers=1, num_heads=2,
                  mask_ratio=0.3, full_mask_probability=0.2, n_refinement_steps=2):
    return MaskedCharacterDecoder(
        le, IN_DIM, HIDDEN_SIZE, context_dim=context_dim,
        max_lemma_len=MAX_LEMMA_LEN, num_layers=num_layers, num_heads=num_heads,
        mask_ratio=mask_ratio, full_mask_probability=full_mask_probability,
        n_refinement_steps=n_refinement_steps)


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
    # With both regimes present, the combined loss must be the *mean of the
    # two groups' per-group losses* (equal weight per regime), not a single
    # token-uniform average (where the larger partial group would dominate).
    # Mask/draw deterministically (rather than relying on random sampling
    # to produce both regimes in a 3-word batch) to make this exact.
    le = make_label_encoder()
    targets, lengths = make_batch(le)
    enc_outs, src_lengths = make_enc_outs()

    dec = make_decoder(le, mask_ratio=0.3, full_mask_probability=0.5)
    logits = dec(targets, lengths, enc_outs, src_lengths)

    full_draw = torch.tensor([True, False, True])
    dec._last_full_mask_draw = full_draw
    dec._last_mask_positions = dec._valid_mask(lengths.clamp(max=MAX_LEMMA_LEN))

    combined = dec.loss(logits, targets)

    pad = le.get_pad()
    flat_targets = dec._pad_or_truncate(targets).masked_fill(~dec._last_mask_positions, pad)
    full_loss = torch.nn.functional.cross_entropy(
        logits[:, full_draw].reshape(-1, len(le)), flat_targets[:, full_draw].reshape(-1),
        weight=dec.nll_weight, reduction="mean", ignore_index=pad,
        label_smoothing=dec.label_smoothing)
    partial_loss = torch.nn.functional.cross_entropy(
        logits[:, ~full_draw].reshape(-1, len(le)), flat_targets[:, ~full_draw].reshape(-1),
        weight=dec.nll_weight, reduction="mean", ignore_index=pad,
        label_smoothing=dec.label_smoothing)

    assert torch.isclose(combined, (full_loss + partial_loss) / 2, atol=1e-5)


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
