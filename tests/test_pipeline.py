"""Pipeline behaviour with a fake retriever and a fake language model."""

import re

import pytest

from evaluation.evaluate_answers import ungrounded_items
from src import vector_store
from src.llm import LLMError, get_llm
from src.pipeline import NO_ANSWER, RagPipeline, Turn, verify_citations

PASSAGE = {"document": "admissions.pdf", "title": "Admission", "page": 2, "section": "",
           "text": "IELTS 5.5", "search_text": "Admission\nIELTS 5.5"}


class FakeRetriever:
    def __init__(self, passages):
        self.passages, self.queries = passages, []

    def search(self, query, top_k, mode):
        self.queries.append(query)
        return self.passages[:top_k]


class FakeLLM:
    name = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def stream(self, system, messages):
        self.calls.append(messages)
        yield from re.findall(r"\s*\S+", self.replies.pop(0))


def test_answer_uses_context_and_keeps_citation():
    llm = FakeLLM("5.5[1]")
    turn = RagPipeline(FakeRetriever([PASSAGE]), llm).ask("What IELTS score?")
    assert turn.cited == [1] and not turn.refused
    assert "page 2" in llm.calls[0][0]["content"] and "IELTS 5.5" in llm.calls[0][0]["content"]


def test_invented_citation_numbers_are_ignored():
    assert Turn("q", passages=[PASSAGE], answer="A [1, 7] and B [9]").cited == [1]


def test_no_passages_means_refusal_without_calling_the_model():
    llm = FakeLLM()
    assert RagPipeline(FakeRetriever([]), llm).ask("anything").refused and not llm.calls


def test_refusal_is_recognised():
    assert Turn("q", answer=NO_ANSWER).refused


def test_text_after_a_refusal_is_dropped():
    turn = RagPipeline(FakeRetriever([PASSAGE]), FakeLLM(NO_ANSWER + " [1]")).ask("q")
    assert turn.refused and turn.answer == NO_ANSWER and turn.cited == []


def test_missing_citation_is_added_only_when_supported():
    supported = RagPipeline(FakeRetriever([PASSAGE]), FakeLLM("IELTS 5.5")).ask("q")
    unsupported = RagPipeline(FakeRetriever([PASSAGE]), FakeLLM("Bring your passport")).ask("q")
    assert supported.cited == [1] and unsupported.cited == []


def test_follow_up_is_rewritten_before_search():
    retriever = FakeRetriever([PASSAGE])
    history = [{"role": "user", "content": "IELTS score?"}, {"role": "assistant", "content": "5.5"}]
    RagPipeline(retriever, FakeLLM("TOEFL?", "52[1]")).ask("and TOEFL?", history)
    assert retriever.queries == ["TOEFL?"]


def test_missing_model_raises_a_readable_error():
    pipeline = RagPipeline(FakeRetriever([PASSAGE]), None)
    with pytest.raises(LLMError):
        pipeline.ask("q")


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        get_llm("something-else")


def test_missing_index_explains_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.build_index"):
        vector_store.load_store(tmp_path)


def test_invented_number_is_flagged():
    assert ungrounded_items(Turn("q", passages=[PASSAGE], answer="You need 5.5 [1].")) == []
    assert ungrounded_items(Turn("q", passages=[PASSAGE], answer="You need 6.5 [1].")) == ["6.5"]


OTHER = {**PASSAGE, "page": 1, "text": "GED 580", "search_text": "Admission\nGED 580"}


def test_wrong_citation_is_corrected():
    assert verify_citations("GED 580 [1].", [PASSAGE, OTHER]) == "GED 580 [2]."


def test_right_citation_is_left_alone():
    assert verify_citations("IELTS 5.5 [1].", [PASSAGE, OTHER]) == "IELTS 5.5 [1]."


def test_citation_to_a_missing_source_is_replaced_or_removed():
    assert verify_citations("GED 580 [6].", [PASSAGE, OTHER]) == "GED 580 [2]."
    assert verify_citations("Bring your passport [6].", [PASSAGE, OTHER]) == "Bring your passport."
