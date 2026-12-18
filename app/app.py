import os
import sys
import time
from io import BytesIO
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Ask your PDF", page_icon="📄", layout="wide")

# Streamlit Community Cloud provides settings as secrets; locally they come from .env.
SECRETS_PROBLEM = ""
try:
    for key in ("GROQ_API_KEY", "LLM_BACKEND", "LLM_MODEL"):
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
    if "GROQ_API_KEY" not in os.environ and st.secrets:
        SECRETS_PROBLEM = (f"Secrets were found ({', '.join(st.secrets)}) but no top-level "
                           "GROQ_API_KEY. Put it on its own line, not under a [section].")
except Exception as exc:  # Raised both for no secrets file (normal locally) and for invalid TOML.
    SECRETS_PROBLEM = ("The app's secrets could not be read. Use the format "
                       'GROQ_API_KEY = "your-key", with the quotes.') if "parsing" in str(exc) else ""

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.pdf_loader import extract_pages_from_pdf
from src.text_splitter import split_pages_into_chunks
from src.vector_store import EMBEDDING_MODEL, build_faiss_index, retrieve_chunks
from src.answer_generator import BACKEND, DEFAULT_MODEL, RATE_LIMITS, check_llm, generate_answer


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def load_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(show_spinner=False, max_entries=5)
def prepare_document(pdf_bytes, filename):
    pages = extract_pages_from_pdf(BytesIO(pdf_bytes), filename)
    chunks = split_pages_into_chunks(pages, chunk_size=700, overlap=200)
    return chunks, build_faiss_index(chunks, load_embedding_model())


@st.cache_data(ttl=120, show_spinner=False)
def llm_status(key_present):
    """Re-checked at most every 2 minutes, or at once when the key appears; spends no chat quota."""
    return check_llm()


def show_turn(turn):
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if turn["error"]:
            st.error(turn["error"])
        else:
            st.markdown(turn["answer"])
        if turn["passages"]:
            with st.expander(f"Sources · {len(turn['passages'])} retrieved passages"):
                st.caption("S1, S2, … refer to these passages. Check that each cited passage "
                           "supports the claim. Scores rank retrieval; they are not answer confidence.")
                for p in turn["passages"]:
                    st.markdown(f"**{p['source_id']}** · page {p['page']} · score {p['score']:.2f}")
                    st.text(p["chunk"])


def show_llm_status(available, message):
    st.subheader("Model")
    st.caption(f"{BACKEND} · `{DEFAULT_MODEL}`")
    wait = RATE_LIMITS.get("limited_until", 0) - time.time()
    if wait > 0:
        st.error(f"Usage limit reached. Try again in about {max(1, round(wait / 60))} minute(s).")
    elif available:
        st.success("Available")
    else:
        st.error(f"Unavailable: {message}")
        if SECRETS_PROBLEM:
            st.caption(SECRETS_PROBLEM)
    remaining = RATE_LIMITS.get("x-ratelimit-remaining-requests")
    limit = RATE_LIMITS.get("x-ratelimit-limit-requests")
    if remaining and limit:
        st.progress(min(1.0, int(remaining) / int(limit)),
                    text=f"{remaining} of {limit} requests left today")
    if BACKEND == "groq":
        st.caption("This demo runs on Groq's free tier. The daily request limit is shared by "
                   "all visitors. If it is reached, please try again later.")


def main():
    available, message = llm_status(bool(os.environ.get("GROQ_API_KEY")))
    with st.sidebar:
        st.header("📄 Document")
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
        doc_info = st.container()

    st.title("Ask your PDF")
    st.caption("Answers come only from the uploaded document and cite the pages they use.")

    if uploaded_file is None:
        st.info("Upload a text-based PDF in the sidebar to start asking questions.", icon="👈")
        col1, col2, col3 = st.columns(3)
        col1.markdown("**1. Upload**  \nThe PDF is split into short passages and indexed.")
        col2.markdown("**2. Ask**  \nThe most relevant passages are found for your question.")
        col3.markdown("**3. Check**  \nThe answer cites its sources, so you can verify every claim.")
        with st.sidebar:
            st.divider()
            show_llm_status(available, message)
        return

    try:
        with st.spinner("Reading and indexing the PDF..."):
            chunks, index = prepare_document(uploaded_file.getvalue(), uploaded_file.name)
    except Exception as exc:
        st.error(f"Could not index this PDF: {exc}")
        st.caption("Use a PDF with selectable text. Scanned pages need OCR first.")
        return

    history = st.session_state.setdefault("history", {}).setdefault(
        (uploaded_file.name, uploaded_file.size), [])
    with doc_info:
        st.caption(f"**{uploaded_file.name}**  \n{len({c['page'] for c in chunks})} pages with text · "
                   f"{len(chunks)} passages")
        if history and st.button("Clear conversation", use_container_width=True):
            history.clear()
            st.rerun()

    for turn in history:
        show_turn(turn)

    question = st.chat_input("Ask a question about the PDF", disabled=not available)
    if question:
        turn = {"question": question, "answer": "", "error": "", "passages": []}
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the document and writing an answer..."):
                turn["passages"] = retrieve_chunks(question, chunks, index, load_embedding_model(), top_k=5)
                try:
                    turn["answer"] = generate_answer(question, turn["passages"])
                except (RuntimeError, ValueError) as exc:
                    turn["error"] = str(exc)
                    llm_status.clear()
        history.append(turn)
        st.rerun()  # Redraw from history so the answer and the quota panel are both current.

    with st.sidebar:
        st.divider()
        show_llm_status(available, message)


if __name__ == "__main__":
    main()
