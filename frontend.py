import logging
from time import perf_counter

import streamlit as st
from google.genai.errors import APIError
from httpx import TimeoutException

from rag import (
    create_answer_chain,
    prepare_video_by_id,
    stream_from_context,
    youtube_id_generator,
)

logger = logging.getLogger(__name__)

st.set_page_config(page_title="RAG implementation on YouTube Video")

@st.cache_resource(show_spinner=False, max_entries=16)
def get_retriever(video_id: str):
    started = perf_counter()
    retriever = prepare_video_by_id(video_id)
    logger.info("Cold video preparation took %.3fs", perf_counter() - started)
    return retriever


def chat_error_message(error: BaseException | None) -> str:
    # LangChain can wrap a Google SDK exception, so inspect explicit causes.
    while error is not None:
        if isinstance(error, APIError):
            if error.code == 503:
                return "Gemini is temporarily unavailable. Wait a moment, then retry your question."
            if error.code == 429:
                return "Gemini's request limit was reached. Wait a moment, then retry your question."
        if isinstance(error, (TimeoutError, TimeoutException)):
            return "The request timed out. You can retry your question."
        error = error.__cause__
    return "The answer could not be completed. You can retry this question."


def answer_question(question: str):
    started = perf_counter()
    with st.chat_message("assistant"):
        status = st.empty()
        status.caption("Searching transcript…")
        try:
            documents = st.session_state.active_retriever.invoke(question)
            retrieved = perf_counter()
            status.caption("Generating answer…")
            if "answer_chain" not in st.session_state:
                st.session_state.answer_chain = create_answer_chain()

            def visible_chunks():
                first_text = True
                for chunk in stream_from_context(
                    st.session_state.answer_chain, documents, question
                ):
                    if first_text and chunk.strip():
                        first_text = False
                        status.empty()
                        logger.info(
                            "Chat retrieval %.3fs, retrieval to first text %.3fs",
                            retrieved - started,
                            perf_counter() - retrieved,
                        )
                    yield chunk

            answer = st.write_stream(visible_chunks())
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("The model returned an empty answer.")
        except Exception as exc:
            logger.exception("Chat turn failed after %.3fs", perf_counter() - started)
            st.session_state.failed_question = question
            st.error(chat_error_message(exc))
        else:
            st.session_state.messages.append({"role": "assistant", "content": answer})
            logger.info("Chat turn completed in %.3fs", perf_counter() - started)
        finally:
            status.empty()


@st.fragment
def render_chat():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    failed_question = st.session_state.get("failed_question")
    retry = st.session_state.pop("retry_requested", False)
    question = st.chat_input(
        "Ask a question about this video",
        submit_mode="disable",
    )
    if question and question.strip():
        st.session_state.pop("failed_question", None)
        question = question.strip()
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        answer_question(question)
    elif retry and failed_question:
        st.session_state.pop("failed_question", None)
        answer_question(failed_question)

    if st.session_state.get("failed_question"):
        st.button(
            "Retry last failed question",
            on_click=st.session_state.update,
            kwargs={"retry_requested": True},
        )


st.title("YouTube Video Q&A")
st.caption("Load a YouTube video, then ask questions about its transcript.")

st.session_state.setdefault("active_video_url", "")
st.session_state.setdefault("messages", [])

with st.form("video_form"):
    video_url = st.text_input(
        "YouTube video link",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    load_video = st.form_submit_button("Load video", type="primary")

if load_video:
    if not video_url.strip():
        st.error("Enter a YouTube video link first.")
    else:
        try:
            video_id = youtube_id_generator(video_url)
            if video_id == st.session_state.get("active_video_id"):
                retriever = st.session_state.active_retriever
            else:
                with st.spinner("Loading transcript and preparing the video..."):
                    retriever = get_retriever(video_id)
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Video preparation failed")
            st.error("Could not prepare this video. Please try again.")
        else:
            if video_id != st.session_state.get("active_video_id"):
                st.session_state.messages = []
                st.session_state.pop("failed_question", None)
                st.session_state.pop("retry_requested", None)
            st.session_state.active_video_id = video_id
            st.session_state.active_video_url = video_url.strip()
            st.session_state.active_retriever = retriever
            st.success("Video is ready. Ask a question below.")

if st.session_state.active_video_url:
    st.video(st.session_state.active_video_url)

    render_chat()
else:
    st.info("Paste a YouTube link above and select **Load video** to begin.")
