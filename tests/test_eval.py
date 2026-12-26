import json

from eval.run_eval import DEFAULT_QUESTIONS, contains_answer, first_hit_rank, is_correct_page, summarize_ranks


def test_page_matching_allows_chunk_starting_on_previous_page():
    assert is_correct_page(163, [163])
    assert is_correct_page(162, [163])      # chunk starts at bottom of 162, runs into 163
    assert not is_correct_page(164, [163])
    assert not is_correct_page(None, [163])


def test_contains_answer_ignores_case_quotes_and_line_breaks():
    chunk = "Certain changes to the inputs\nshouldn\u2019t lead to changes in the output."
    assert contains_answer(chunk, ["changes to the inputs shouldn't lead"])
    assert not contains_answer(chunk, ["model calibration"])
    assert contains_answer(chunk, [])  # no key phrase: any chunk is accepted


def test_first_hit_rank_page_only_vs_strict():
    chunks = [(10, "x"), (163, "noise robustness"), (163, "Data leakage: a form of the label leaks")]
    assert first_hit_rank(chunks, [163], strict=False) == 2
    assert first_hit_rank(chunks, [163], ["form of the label"]) == 3
    assert first_hit_rank(chunks, [163], ["not there"]) is None
    assert first_hit_rank([(1, "a"), (2, "b")], [163], strict=False) is None


def test_summarize_ranks():
    s = summarize_ranks([1, 2, None, 4], ks=[1, 3])
    assert s["hit@1"] == 0.25 and s["hit@3"] == 0.5
    assert abs(s["mrr"] - (1 + 0.5 + 0.25) / 4) < 1e-9


def test_question_file_is_valid():
    lines = [json.loads(l) for l in DEFAULT_QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [q["id"] for q in lines]
    assert len(ids) == len(set(ids))
    for q in lines:
        assert q["question"].strip()
        assert (q["type"] == "out-of-scope") == (q["pages"] == [])
        if q["pages"]:
            assert q["answer_contains"], f"{q['id']} needs key phrases"
