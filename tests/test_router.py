from src.retrieval.router import route_query


def test_summary_requests():
    assert route_query("Summarize the document").is_summary
    assert route_query("give me an overview").is_summary
    r = route_query("Summarize chapter 3 please")
    assert r.is_summary and r.chapter_num == 3
    assert route_query("key points of chapter IV").chapter_num == 4


def test_chapter_mention_alone_is_a_question():
    assert not route_query("What does chapter 3 say about caching?").is_summary
    assert not route_query("How does feature engineering work?").is_summary
