"""Campus Knowledge AI: Streamlit interface. All RAG logic lives in src/."""

import logging

import streamlit as st

from src import config
from src.llm import LLMError
from src.pipeline import RagPipeline, Turn

logger = logging.getLogger(__name__)

EXAMPLES = [
    "What scholarships are available for students?",
    "What are the English requirements for admission?",
    "When are the final exams for term 2/2026?",
    "How can I contact IT support?",
    "What happens if I miss too many classes?",
]

AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}

st.set_page_config(page_title="Campus Knowledge AI", layout="centered")


@st.cache_resource(show_spinner="Loading the search index...")
def load_pipeline() -> RagPipeline:
    """Load the model and index once and share them across reruns and users."""
    pipeline = RagPipeline.load()
    pipeline.retriever.search("warm up", 1)
    return pipeline


def source_label(source: dict) -> str:
    label = f"[{source['number']}] {source['title']}, page {source['page']}"
    return f"{label} ({source['section']})" if source["section"] else label


def show_sources(sources: list[dict]) -> None:
    cited = [s for s in sources if s["cited"]]
    if cited:
        st.caption("Sources: " + "; ".join(source_label(s) for s in cited))
    with st.expander("Supporting passages"):
        for source in sources:
            st.markdown(f"**{source_label(source)}**")
            st.caption(f"File: {source['document']}")
            st.text(source["text"])


def collect_sources(turn: Turn, show_all: bool = False) -> list[dict]:
    """Passages for display. A refusal has no supporting evidence to show."""
    if turn.refused and not show_all:
        return []
    cited = set(turn.cited)
    return [
        {"number": n, "title": p["title"], "page": p["page"], "section": p["section"],
         "document": p["document"], "text": p["text"], "cited": n in cited}
        for n, p in enumerate(turn.passages, start=1)
    ]


def respond(pipeline: RagPipeline, question: str) -> None:
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages if not m.get("error")]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        turn, failed = None, False
        try:
            with st.spinner("Searching the documents..."):
                turn = pipeline.prepare(question, history)
            with st.spinner("Writing an answer..."):
                pieces = pipeline.stream_answer(turn)
                first = next(pieces, "")

            def full_answer():
                yield first
                yield from pieces

            live = st.empty()
            live.write_stream(full_answer())
            text = turn.answer
            live.markdown(text)  # same answer, with verified citations
        except LLMError as error:
            failed, text = True, str(error)
            st.warning(text)
        except Exception:
            logger.exception("Unexpected failure while answering")
            failed, text = True, "Something went wrong while answering. Please try again."
            st.error(text)

        sources = collect_sources(turn, show_all=failed) if turn else []
        if sources:
            show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources, "error": failed})


def sidebar(pipeline: RagPipeline) -> None:
    with st.sidebar:
        st.subheader("About")
        st.write(
            "Answers questions using seven Stamford International University "
            "documents and shows the pages it used.")
        st.caption(
            "Independent student portfolio project. Not an official university service.")
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.subheader("Limitations")
        st.markdown(
            "- It only knows the documents listed below.\n"
            "- The student handbook file is named 2024, but its cover says 2022. "
            "Rules may have changed.\n"
            "- AI answers can be wrong. Check the source page, and confirm "
            "important matters with the university.")

        with st.expander("Documents"):
            for title in config.DOCUMENT_TITLES.values():
                st.markdown(f"- {title}")
        st.caption(f"Model: {pipeline.llm.name if pipeline.llm else 'none (passages only)'}")


def main() -> None:
    st.session_state.setdefault("messages", [])
    st.title("Campus Knowledge AI")
    st.caption("Ask about admissions, academic rules, dates, scholarships and campus services.")

    try:
        pipeline = load_pipeline()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    sidebar(pipeline)

    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            if message.get("error"):
                st.warning(message["content"])
            else:
                st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])

    typed = st.chat_input("Ask a question about the university", max_chars=500)
    chosen = None
    if not st.session_state.messages and not typed:
        st.markdown("**Example questions**")
        for example in EXAMPLES:
            if st.button(example, use_container_width=True):
                chosen = example

    question = typed or chosen
    if question and question.strip():
        respond(pipeline, question.strip())
        if chosen:
            st.rerun()  # redraw without the example buttons


main()
