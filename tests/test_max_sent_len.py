from piethunder.data.dataset.dataset_tsv import PieDatasetFromTSV
from piethunder.data.label_encoder import MultiLabelEncoder
from piethunder.utils.task import Task

SENTS = [(["a", "b", "c", "d", "e", "f", "g"], {"lemma": list("abcdefg")}), (["h", "i"], {"lemma": ["h", "i"]})]


def make(tmp_path, max_sent_len, max_sents=None):
    tsv = tmp_path / "d.tsv"
    rows = ["token\tlemma"]
    for words, tasks in SENTS:
        rows += [f"{w}\t{l}" for w, l in zip(words, tasks["lemma"])] + [""]
    tsv.write_text("\n".join(rows) + "\n")
    task = Task(name="lemma", level="char", decoder="attentional", eos=True, bos=True)
    mle = MultiLabelEncoder(tasks=[task], word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS)
    return PieDatasetFromTSV(str(tsv), ["lemma"], label_encoder=mle, tasks_columns={"lemma": 1}, header=True,
                             max_sent_len=max_sent_len, max_sents=max_sents)


def test_long_sentences_are_chunked(tmp_path):
    ds = make(tmp_path, 3)
    assert len(ds) == 4 and ds.sent_lengths == [3, 3, 1, 2]
    assert [ds[i]["raw_words"] for i in range(4)] == [["a", "b", "c"], ["d", "e", "f"], ["g"], ["h", "i"]]
    assert ds[1]["raw_tasks"]["lemma"] == ["d", "e", "f"]


def test_no_limit_keeps_sentences_whole(tmp_path):
    ds = make(tmp_path, None)
    assert len(ds) == 2 and len(ds[0]["raw_words"]) == 7


def test_sentence_labels_follow_the_chunks(tmp_path):
    ds = make(tmp_path, 3)
    assert ds.sentence_labels("lemma") == [["a", "b", "c"], ["d", "e", "f"], ["g"], ["h", "i"]]


def test_max_sents_counts_chunks(tmp_path):
    assert len(make(tmp_path, 3, max_sents=2)) == 2


def test_split_lengths_prefers_punctuation():
    from piethunder.data.dataset.dataset_tsv import split_lengths
    forms = ["a"] * 4 + ["b·"] + ["c"] * 3 + [";"] + ["d"] * 6      # 15 tokens; boundaries at index 4 and 8
    assert split_lengths(forms, 6) == [6, 6, 3]                      # fixed cuts
    assert split_lengths(forms, 6, ".;·") == [5, 4, 6]               # after "b·", after ";", then the rest
    assert split_lengths(["a"] * 5, 6, ".;") == [5]                  # short sentences untouched
    assert split_lengths(["x"] * 13, 6, ".;") == [6, 6, 1]           # no boundary: hard cuts


def test_min_ratio_avoids_tiny_chunks():
    from piethunder.data.dataset.dataset_tsv import split_lengths
    forms = ["a·"] + ["b"] * 11                                       # boundary at the very first token
    assert split_lengths(forms, 6, "·") == [6, 6]                     # 1-token chunk refused (< 25 % of 6)


def test_dataset_uses_split_chars(tmp_path):
    words = ["a", "b", "c·", "d", "e", "f", "g"]            # one 7-token sentence, a boundary after "c·"
    tsv = tmp_path / "p.tsv"
    tsv.write_text("token\tlemma\n" + "\n".join(f"{w}\t{w}" for w in words) + "\n\n")
    task = Task(name="lemma", level="char", decoder="attentional", eos=True, bos=True)
    mle = MultiLabelEncoder(tasks=[task], word_min_freq=1, char_min_freq=1)
    mle.fit([(words, {"lemma": words})])
    kw = dict(label_encoder=mle, tasks_columns={"lemma": 1}, header=True, max_sent_len=5)
    plain = PieDatasetFromTSV(str(tsv), ["lemma"], **kw)
    aware = PieDatasetFromTSV(str(tsv), ["lemma"], split_chars="·;.", **kw)
    assert plain.sent_lengths == [5, 2] and aware.sent_lengths == [3, 4]
    assert aware[0]["raw_words"] == ["a", "b", "c·"] and aware[1]["raw_words"] == ["d", "e", "f", "g"]
    assert aware.sentence_labels("lemma") == [["a", "b", "c·"], ["d", "e", "f", "g"]]
