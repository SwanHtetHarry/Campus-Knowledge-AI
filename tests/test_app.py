"""Interface behaviour, run without a browser, index or language model."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.llm import LLMError
from src.pipeline import NO_ANSWER, RagPipeline

PASSAGE = {"document": "admissions.pdf", "title": "Admission", "page": 2, "section": "",
           "text": "IELTS 5.5", "search_text": "Admission\nIELTS 5.5"}


class FakeRetriever:
    def search(self, *args):
        return [PASSAGE]


class FakeLLM:
    name = "fake"

    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def stream(self, system, messages):
        if self.error:
            raise self.error
        yield self.reply


def open_app(monkeypatch, llm):
    st.cache_resource.clear()
    monkeypatch.setattr(RagPipeline, "load", classmethod(lambda cls: cls(FakeRetriever(), llm)))
    return AppTest.from_file("../app.py", default_timeout=20).run()


def test_answer_source_and_clear(monkeypatch):
    app = open_app(monkeypatch, FakeLLM("IELTS 5.5 [1]"))
    app.chat_input[0].set_value("Which IELTS score?").run()
    assert not app.exception
    assert any("IELTS 5.5 [1]" in m.value for m in app.markdown)
    assert any("Admission, page 2" in c.value for c in app.caption)

    next(b for b in app.button if b.label == "Clear conversation").click().run()
    assert app.session_state.messages == [] and not app.chat_message


def test_refusal_shows_no_sources(monkeypatch):
    app = open_app(monkeypatch, FakeLLM(NO_ANSWER))
    app.chat_input[0].set_value("Wi-Fi password?").run()
    assert not any(c.value.startswith("Sources:") for c in app.caption)


@pytest.mark.parametrize("llm, message", [
    (FakeLLM(error=LLMError("Ollama is not running.")), "Ollama is not running."),
    (FakeLLM(error=RuntimeError("secret detail")), "Something went wrong"),
    (None, "No language model is configured"),
])
def test_model_failure_still_shows_passages(monkeypatch, llm, message):
    app = open_app(monkeypatch, llm)
    app.chat_input[0].set_value("Which IELTS score?").run()
    assert not app.exception
    shown = " ".join(e.value for e in [*app.warning, *app.error])
    assert message in shown and "secret detail" not in shown
    assert any(t.value == "IELTS 5.5" for t in app.text)


def test_missing_index_tells_the_user_what_to_run(monkeypatch):
    st.cache_resource.clear()

    def fail(cls):
        raise FileNotFoundError("Run: python -m src.build_index")

    monkeypatch.setattr(RagPipeline, "load", classmethod(fail))
    app = AppTest.from_file("../app.py", default_timeout=20).run()
    assert "src.build_index" in app.error[0].value and not app.chat_input
