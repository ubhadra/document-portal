# streamlit.py
import os
import io
import time
from pathlib import Path
from typing import List, Tuple, Optional

import streamlit as st
from dotenv import load_dotenv

# --- Load env early ---
load_dotenv()

# ---------- App constants ----------
FAISS_BASE = Path(os.getenv("FAISS_BASE", "faiss_index"))
FAISS_INDEX_NAME = os.getenv("FAISS_INDEX_NAME", "index")
UPLOAD_BASE = Path(os.getenv("UPLOAD_BASE", "data")) / "uploads"

PROVIDER = os.getenv("MODEL_PROVIDER", "").lower()  # "groq" or "openai"
GROQ_KEY = os.getenv("GROQ_API_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

EMBED_MODEL_OPENAI = os.getenv("EMBED_MODEL_OPENAI", "text-embedding-3-large")
CHAT_MODEL_OPENAI = os.getenv("CHAT_MODEL_OPENAI", "gpt-4o-mini")
CHAT_MODEL_GROQ = os.getenv("CHAT_MODEL_GROQ", "llama-3.1-70b-versatile")

# ---------- Imports that may be heavy ----------
import pandas as pd
import docx2txt
import pdfplumber

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from langchain_community.vectorstores import FAISS
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

# Embeddings + LLM providers (lazy switch)
if GROQ_KEY and (PROVIDER == "groq" or not OPENAI_KEY):
    from langchain_groq import ChatGroq
    from langchain_openai import OpenAIEmbeddings  # we can still use OpenAI embeddings if OPENAI_KEY exists
    LLM_PROVIDER = "groq"
else:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    LLM_PROVIDER = "openai"

# ---------- Small helpers ----------
def ensure_dirs():
    FAISS_BASE.mkdir(parents=True, exist_ok=True)
    UPLOAD_BASE.mkdir(parents=True, exist_ok=True)

def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def _read_md(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def _read_pdf(path: Path) -> str:
    out = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            out.append(page.extract_text() or "")
    return "\n".join(out)

def _read_docx(path: Path) -> str:
    return docx2txt.process(str(path)) or ""

def _read_csv(path: Path) -> str:
    df = pd.read_csv(path)
    return df.to_csv(index=False)

def _read_xlsx(path: Path) -> str:
    dfs = pd.read_excel(path, sheet_name=None)
    parts = []
    for name, df in dfs.items():
        df = df.fillna("")
        parts.append(f"# Sheet: {name}\n" + df.to_csv(index=False))
    return "\n\n".join(parts)

EXT_READERS = {
    ".txt": _read_txt,
    ".md": _read_md,
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".csv": _read_csv,
    ".xlsx": _read_xlsx,
}

def load_file(path: Path) -> Optional[str]:
    reader = EXT_READERS.get(path.suffix.lower())
    if not reader:
        return None
    try:
        return reader(path)
    except Exception as e:
        st.warning(f"Failed to parse {path.name}: {e}")
        return None

def chunk_docs(raw_docs: List[Document], chunk_size=800, chunk_overlap=200) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    return splitter.split_documents(raw_docs)

def get_embeddings():
    # Prefer OpenAI embeddings if key exists; otherwise ask user to add.
    if OPENAI_KEY:
        return OpenAIEmbeddings(model=EMBED_MODEL_OPENAI, api_key=OPENAI_KEY)
    else:
        st.error("OPENAI_API_KEY not found. Please add it to your .env to build embeddings.")
        st.stop()

def get_llm():
    if LLM_PROVIDER == "groq":
        return ChatGroq(model=CHAT_MODEL_GROQ, api_key=GROQ_KEY, temperature=0.2)
    # default OpenAI
    return ChatOpenAI(model=CHAT_MODEL_OPENAI, api_key=OPENAI_KEY, temperature=0.2)

def save_uploaded_files(files: List[io.BytesIO]) -> List[Path]:
    saved = []
    for f in files:
        if not f:
            continue
        fname = Path(f.name).name
        dest = UPLOAD_BASE / fname
        with open(dest, "wb") as out:
            out.write(f.read())
        saved.append(dest)
    return saved

def build_or_update_index(files: List[Path]) -> Tuple[FAISS, int]:
    # Load -> to LC Documents with metadata
    docs_raw: List[Document] = []
    for p in files:
        txt = load_file(p)
        if not txt:
            continue
        meta = {
            "source": str(p),
            "file_name": p.name,
            "ext": p.suffix.lower(),
        }
        docs_raw.append(Document(page_content=txt, metadata=meta))

    if not docs_raw:
        return None, 0

    docs = chunk_docs(docs_raw)
    emb = get_embeddings()

    # Build or load existing FAISS
    index_path = FAISS_BASE / FAISS_INDEX_NAME
    if (index_path / "index.faiss").exists() and (index_path / "index.pkl").exists():
        db = FAISS.load_local(str(index_path), emb, allow_dangerous_deserialization=True)
        db.add_documents(docs)
    else:
        db = FAISS.from_documents(docs, emb)

    db.save_local(str(index_path))
    return db, len(docs)

def load_index_if_exists() -> Optional[FAISS]:
    index_path = FAISS_BASE / FAISS_INDEX_NAME
    if (index_path / "index.faiss").exists() and (index_path / "index.pkl").exists():
        return FAISS.load_local(str(index_path), get_embeddings(), allow_dangerous_deserialization=True)
    return None

def retrieve(db: FAISS, query: str, k: int = 5) -> List[Document]:
    retriever = db.as_retriever(search_kwargs={"k": k})
    return retriever.get_relevant_documents(query)

def answer_with_citations(query: str, ctx_docs: List[Document], llm) -> Tuple[str, List[Tuple[str, str]]]:
    # Compose a compact context
    ctx_snippets = []
    sources = []
    for i, d in enumerate(ctx_docs):
        snippet = d.page_content[:1200]
        ctx_snippets.append(f"[{i+1}] Source: {d.metadata.get('file_name','unknown')}\n{snippet}")
        sources.append((d.metadata.get("file_name", "unknown"), d.metadata.get("source", "")))
    context = "\n\n".join(ctx_snippets)

    system = (
        "You are a precise project analyst. "
        "Answer strictly from the provided context. If not found, say you don't have that info. "
        "When possible, give bullet points."
    )
    prompt = f"{system}\n\nUser Question:\n{query}\n\nContext:\n{context}\n\nAnswer:"
    resp = llm.invoke(prompt)
    answer = getattr(resp, "content", str(resp))

    # Deduplicate sources
    seen = set()
    uniq_sources = []
    for name, path in sources:
        if (name, path) not in seen:
            uniq_sources.append((name, path))
            seen.add((name, path))
    return answer, uniq_sources

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Project Knowledge Portal (Local)", layout="wide")
ensure_dirs()

st.sidebar.subheader("⚙️ Settings")
st.sidebar.write(f"FAISS base: `{FAISS_BASE}`")
st.sidebar.write(f"Index name: `{FAISS_INDEX_NAME}`")
provider_shown = "Groq" if LLM_PROVIDER == "groq" else "OpenAI"
st.sidebar.write(f"LLM provider: **{provider_shown}**")
st.sidebar.caption("Set .env: OPENAI_API_KEY, GROQ_API_KEY (optional), FAISS_BASE, FAISS_INDEX_NAME, UPLOAD_BASE")

st.title("🗂️ Project Knowledge Portal — Local RAG")
st.caption("Upload docs → Index → Ask questions with citations. Works with PDF/DOCX/CSV/XLSX/TXT/MD")

tabs = st.tabs(["📥 Ingest", "💬 Ask", "🧪 Admin/Health"])

# ---------- Ingest Tab ----------
with tabs[0]:
    st.subheader("Upload & Index")
    uploads = st.file_uploader(
        "Drop project documents (JIRA exports, scope docs, test reports, etc.)",
        type=["pdf", "docx", "csv", "xlsx", "txt", "md"],
        accept_multiple_files=True,
    )
    col_u1, col_u2 = st.columns([1,1])
    with col_u1:
        if st.button("Save Files"):
            if not uploads:
                st.warning("Please add at least one file.")
            else:
                paths = save_uploaded_files(uploads)
                st.success(f"Saved {len(paths)} file(s) to {UPLOAD_BASE}")

    with col_u2:
        if st.button("Build / Update Index"):
            files = list(UPLOAD_BASE.glob("*"))
            if not files:
                st.warning(f"No files found in {UPLOAD_BASE}. Upload first.")
            else:
                with st.spinner("Indexing… (chunk → embed → save)"):
                    db, n_chunks = build_or_update_index(files)
                    if db is not None:
                        st.success(f"Indexed {len(files)} file(s) into {FAISS_BASE/FAISS_INDEX_NAME} ({n_chunks} chunks).")

    st.markdown("**Files in uploads:**")
    file_list = sorted([p.name for p in UPLOAD_BASE.glob('*')])
    if file_list:
        st.write("\n".join(f"- {n}" for n in file_list))
    else:
        st.write("_No files yet_")

# ---------- Ask Tab ----------
with tabs[1]:
    st.subheader("Ask your question")
    db = load_index_if_exists()
    if not db:
        st.info("Index not found. Please upload files and click **Build / Update Index** in the Ingest tab.")
    else:
        # Chat history
        history = StreamlitChatMessageHistory(key="chat_history")
        if "ready" not in st.session_state:
            history.clear()
            st.session_state.ready = True

        for msg in history.messages:
            with st.chat_message(msg.type):
                st.markdown(msg.content)

        user_q = st.chat_input("e.g., Summarize the scope of Release 5.2 in 5 points")
        if user_q:
            llm = get_llm()
            with st.chat_message("user"):
                st.markdown(user_q)
            history.add_user_message(user_q)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving and thinking…"):
                    docs = retrieve(db, user_q, k=5)
                    answer, sources = answer_with_citations(user_q, docs, llm)
                    st.markdown(answer)

                    if sources:
                        st.markdown("---")
                        st.markdown("**Sources**")
                        for i, (name, path) in enumerate(sources, start=1):
                            st.markdown(f"{i}. `{name}`  \n<small>{path}</small>", unsafe_allow_html=True)

            history.add_ai_message(answer)

# ---------- Admin Tab ----------
with tabs[2]:
    st.subheader("Index Health")
    idx_path = FAISS_BASE / FAISS_INDEX_NAME
    exists = (idx_path / "index.faiss").exists()
    st.write(f"Index present: **{exists}**")
    st.write(f"Index path: `{idx_path}`")
    st.write(f"Uploads path: `{UPLOAD_BASE}`")

    if st.button("Clear Chat History"):
        st.session_state.pop("chat_history", None)
        st.success("Cleared chat history.")

    if st.button("Delete Index"):
        try:
            for p in idx_path.glob("*"):
                p.unlink(missing_ok=True)
            idx_path.rmdir()
            st.success("Index deleted.")
        except Exception as e:
            st.error(f"Could not delete index: {e}")
