"""CPU benchmark helpers (sampling and table formatting)."""


def test_cpu_benchmark_sampling_and_table(tmp_path):
    from piethunder.benchmark import format_table, sample_test_file
    tsv = tmp_path / "t.tsv"
    tsv.write_text("token\tlemma\n" + "\n".join(f"w{i}\tl{i}" for i in range(10)) + "\n\nx\ty\n")
    out = tmp_path / "s.tsv"
    sents = sample_test_file(str(tsv), str(out), tokens=4, max_sent_len=3, seed=0)
    assert sum(len(s) for s in sents) >= 4 and all(len(s) <= 3 for s in sents)
    assert out.read_text().startswith("token\tlemma\n")
    rows = [{"variant": "fp32", "threads": 1, "tok_s": 100.0, "speedup": 1.0, "acc": {"lemma": 0.97}},
            {"variant": "int8", "threads": 1, "tok_s": 150.0, "speedup": 1.5, "acc": {"lemma": 0.969}}]
    assert "1.50x" in format_table(rows, ["lemma"])
