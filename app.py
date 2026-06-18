"""Streamlit chat UI for the config RAG.

    streamlit run app.py

Two modes (toggle in the sidebar):
  - Agent (LLM)   : grounded natural-language answer + sources  (needs LLM key/quota)
  - Retrieval only: raw vector search results, no LLM           (free, no quota)
"""
from __future__ import annotations

import os

import streamlit as st

from rag.config import get_settings
from rag.ingest import ingest

st.set_page_config(page_title="Config RAG", page_icon="🔎", layout="wide")

settings = get_settings()
INDEX_READY = os.path.exists(os.path.join(settings.index_dir, "faiss.index")) or \
    settings.vector_backend != "faiss"


@st.cache_resource(show_spinner="Loading retriever / embeddings…")
def get_retriever():
    from rag.retriever import Retriever
    return Retriever(settings)


@st.cache_resource(show_spinner="Connecting agent / LLM…")
def get_agent():
    from rag.agent import RagAgent
    return RagAgent(settings)


def render_sources(searches_or_hits) -> None:
    """Show retrieved config entries in an expander."""
    rows = []
    if searches_or_hits and isinstance(searches_or_hits[0], dict) and "results" in searches_or_hits[0]:
        # agent: list of {query, results:[...]}
        for s in searches_or_hits:
            for r in s["results"]:
                rows.append(r)
    else:
        # retrieval: list of SearchHit
        for h in searches_or_hits:
            rows.append({
                "file": h.metadata.get("file"),
                "key": h.metadata.get("key") or h.metadata.get("arg"),
                "value": h.metadata.get("value"),
                "score": round(h.score, 4),
            })
    if not rows:
        return
    # de-dupe by (file,key) keeping best score
    seen = {}
    for r in rows:
        k = (r.get("file"), r.get("key"))
        if k not in seen or (r.get("score") or 0) > (seen[k].get("score") or 0):
            seen[k] = r
    with st.expander(f"📎 sources ({len(seen)})", expanded=False):
        st.dataframe(list(seen.values()), use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Config")
    st.caption("Active backends (set in `.env`)")
    st.write(f"**Vector store:** `{settings.vector_backend}`")
    st.write(f"**Embeddings:** `{settings.embedding_provider}`")
    st.write(f"**LLM:** `{settings.llm_provider}`")
    model = settings.openai_model or settings.agent_model
    st.write(f"**Model:** `{model}`")

    st.divider()
    mode = st.radio(
        "Mode",
        ["Agent (LLM)", "Retrieval only"],
        help="Retrieval only needs no LLM key/quota — good for testing search.",
    )
    top_k = st.slider("Results (top_k)", 1, 10, settings.top_k)

    st.divider()
    if st.button("🔁 Rebuild index", use_container_width=True):
        with st.spinner("Ingesting…"):
            n = ingest(settings, verbose=False)
        get_retriever.clear()
        get_agent.clear()
        st.success(f"Indexed {n} chunks.")

    if not INDEX_READY:
        st.warning("No index found. Click **Rebuild index** first.")

# --------------------------------------------------------------------------- #
# Main chat
# --------------------------------------------------------------------------- #
st.title("🔎 Config RAG")
st.caption("Ask about hostnames, ports, heap/memory, JVM args and other properties.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources") is not None:
            render_sources(turn["sources"])

prompt = st.chat_input("e.g. what http and https ports does REF-SERVER use?")
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            if mode == "Retrieval only":
                hits = get_retriever().search(prompt, k=top_k)
                if hits:
                    answer = "\n".join(
                        f"- **{h.metadata.get('file')}** — "
                        f"`{h.metadata.get('key') or h.metadata.get('arg')}`"
                        f"{' = `' + str(h.metadata.get('value')) + '`' if h.metadata.get('value') else ''}"
                        f"  _(score {h.score:.3f})_"
                        for h in hits
                    )
                else:
                    answer = "_No matches. Try rebuilding the index._"
                st.markdown(answer)
                render_sources(hits)
                st.session_state.history.append(
                    {"role": "assistant", "content": answer, "sources": hits}
                )
            else:
                with st.spinner("Thinking…"):
                    result = get_agent().ask(prompt)
                st.markdown(result.answer)
                render_sources(result.searches)
                st.caption(f"{result.steps} step(s), {len(result.searches)} search(es)")
                st.session_state.history.append(
                    {"role": "assistant", "content": result.answer, "sources": result.searches}
                )
        except FileNotFoundError:
            st.error("No index found. Click **Rebuild index** in the sidebar.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")
            if "insufficient_quota" in str(exc) or "429" in str(exc):
                st.info("Your LLM account is out of quota. Add billing, or switch to "
                        "**Retrieval only** mode in the sidebar to test without an LLM.")
