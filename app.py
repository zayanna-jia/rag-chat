"""
DBpedia topic-routed RAG чат — Streamlit Community Cloud
Khandelwal (2025) BERTopic labeling бие даалтын RAG өргөтгөл.

Өгөгдөл (`data/` хавтсанд байх ёстой):
  data/docs_with_summary.csv   doc_id, text, gold, summary
  data/doc_topics.csv          doc_id, topic
  data/labels.csv              topic, size, keywords, <5 label condition>
"""
import gc
import re
from pathlib import Path
from threading import Thread

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# ---------------------------------------------------------------- тохиргоо
DATA_DIR = Path(__file__).parent / "data"
EMB_MODEL = "all-MiniLM-L6-v2"
# Хэрэв Streamlit Cloud дээр RAM хүрэхгүй унавал "Qwen/Qwen2.5-0.5B-Instruct" болгоорой.
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_LABEL_COND = "a3_largest_sub"
TOP_TOPICS = 2
TOP_K = 5
CTX_WORDS = 120
MAX_PROMPT_TOKENS = 1400
MAX_NEW_TOKENS = 220

SYSTEM = (
    "You are a helpful assistant that answers questions using ONLY the provided documents. "
    "Cite every fact with its document id in square brackets, e.g. [d00012]. "
    "If the documents do not contain the answer, say: \"I could not find this in the documents.\" "
    "Be concise (at most 5 sentences)."
)

st.set_page_config(page_title="DBpedia Topic-Routed RAG", layout="wide")


def trunc(s, n=CTX_WORDS):
    return " ".join(str(s).split()[:n])


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- өгөгдөл & index (Cache)
@st.cache_resource(show_spinner="Өгөгдөл болон embedding индекс ачаалж байна...")
def load_data_and_index():
    docs = pd.read_csv(DATA_DIR / "docs_with_summary.csv")
    doc_topics = pd.read_csv(DATA_DIR / "doc_topics.csv")[["doc_id", "topic"]]
    docs = docs.merge(doc_topics, on="doc_id", how="left")
    labels_df = pd.read_csv(DATA_DIR / "labels.csv")

    label_conds = [
        c for c in ["keywords_only", "a1_overlap", "a2_tfidf", "a3_largest_sub", "a4_diverse_sub"]
        if c in labels_df.columns
    ]

    encoder = SentenceTransformer(EMB_MODEL, device="cpu")
    D = encoder.encode(
        docs["text"].astype(str).tolist(),
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )

    topic_ids = labels_df["topic"].astype(int).tolist()
    topic_rows = {t: np.where((docs["topic"] == t).values)[0] for t in topic_ids}
    outlier_rows = np.where((docs["topic"] == -1).values)[0]

    centroids = []
    for t in topic_ids:
        rows = topic_rows[t]
        if len(rows) > 0:
            centroids.append(D[rows].mean(0))
        else:
            centroids.append(np.zeros(D.shape[1], dtype=D.dtype))
    T_cent = np.stack(centroids)
    norms = np.linalg.norm(T_cent, axis=1, keepdims=True)
    T_cent = np.divide(T_cent, norms, out=np.zeros_like(T_cent), where=norms != 0)

    return docs, labels_df, label_conds, encoder, D, topic_rows, outlier_rows, T_cent


@st.cache_resource(show_spinner="Topic label индекс бэлдэж байна...")
def get_label_index(cond):
    _, labels_df, _, encoder, _, _, _, _ = load_data_and_index()
    topics = labels_df[["topic", "size", "keywords", cond]].rename(columns={cond: "label"}).copy()
    topics["topic"] = topics["topic"].astype(int)
    texts = (topics["label"].astype(str) + ": " + topics["keywords"].astype(str)).tolist()
    T_label = encoder.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    return topics, T_label


@st.cache_resource(show_spinner=f"{LLM_MODEL} модель ачаалж байна (1–2 минут болж магадгүй)...")
def load_llm():
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    llm_model.eval()
    return tok, llm_model


# ---------------------------------------------------------------- хайлт & хариулт
def search_docs(q, mode, cond, k=TOP_K, m=TOP_TOPICS):
    _, _, _, _, D, topic_rows, outlier_rows, T_cent = load_data_and_index()
    if mode == "flat":
        return np.argsort(-(D @ q))[:k], []

    topics, T_label = get_label_index(cond)
    s = (T_label @ q + T_cent @ q) / 2
    idx = np.argsort(-s)[:m]
    chosen = [(int(topics["topic"].iloc[i]), topics["label"].iloc[i], float(s[i])) for i in idx]

    cand_list = [topic_rows[t] for t, _, _ in chosen if len(topic_rows[t]) > 0]
    if len(outlier_rows) > 0:
        cand_list.append(outlier_rows)
    cand = np.concatenate(cand_list) if cand_list else np.arange(len(D))
    scores = D[cand] @ q
    return cand[np.argsort(-scores)[:k]], chosen


def generate_response(question, history_pairs, mode, cond):
    docs, _, _, encoder, _, _, _, _ = load_data_and_index()
    tok, llm_model = load_llm()

    q = encoder.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
    top, chosen = search_docs(q, mode, cond)

    ctx = "\n\n".join(f"[{docs.doc_id.iloc[i]}] {trunc(docs.text.iloc[i])}" for i in top)
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, a in (history_pairs or [])[-1:]:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": f"Documents:\n{ctx}\n\nQuestion: {question}"})

    inp = tok.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        truncation=True,
        max_length=MAX_PROMPT_TOKENS,
    )
    inp = {k: v.to(llm_model.device) for k, v in inp.items()}
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    err = {}

    def _run():
        try:
            with torch.inference_mode():
                llm_model.generate(
                    **inp,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    streamer=streamer,
                )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            err["msg"] = str(e)
            streamer.end()

    th = Thread(target=_run)
    th.start()

    topics_txt = " | ".join(f"{l} ({s:.2f})" for _, l, s in chosen) or "— (flat горим)"
    src_df = docs.iloc[top][["doc_id", "gold", "topic"]].reset_index(drop=True)

    def stream_tokens():
        for piece in streamer:
            yield piece
        th.join()
        _free()
        if "msg" in err:
            yield (
                "\n\n⚠️ Санах ой дутагдсан эсвэл дотоод алдаа гарлаа. "
                "Богино асуулт эсвэл 'Шинэ яриа' товчоор дахин оролдоно уу.\n\n"
                f"`{err['msg'][:200]}`"
            )

    return stream_tokens, topics_txt, src_df


# ---------------------------------------------------------------- UI
docs, labels_df, LABEL_CONDS, _, _, _, _, _ = load_data_and_index()
default_idx = LABEL_CONDS.index(DEFAULT_LABEL_COND) if DEFAULT_LABEL_COND in LABEL_CONDS else 0

st.title("DBpedia Topic-Routed RAG")
st.caption(
    f"`{LLM_MODEL}` · CPU · Khandelwal (2025) BERTopic labeling дээр суурилсан RAG демо. "
    "Асуултаа англиар бичихийг зөвлөнө (DBpedia корпус англи хэл дээр)."
)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_topics" not in st.session_state:
    st.session_state.last_topics = "—"
if "last_sources" not in st.session_state:
    st.session_state.last_sources = pd.DataFrame(columns=["doc_id", "gold", "topic", "cited"])
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Хажуугийн цэс (Тохиргоо & Эх сурвалж)
with st.sidebar:
    st.header("Тохиргоо")
    mode = st.radio("Хайлтын горим", ["routed", "flat"], index=0, horizontal=True)
    cond = st.selectbox("Routing label (нөхцөл)", LABEL_CONDS, index=default_idx)

    if st.button("🗑️ Шинэ яриа эхлүүлэх", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_topics = "—"
        st.session_state.last_sources = pd.DataFrame(columns=["doc_id", "gold", "topic", "cited"])
        st.rerun()

    st.divider()
    st.subheader("Жишээ асуултууд")
    examples = [
        "Which companies are described in the documents, and what do they do?",
        "Tell me about a river in Europe.",
        "Who won the 2030 FIFA World Cup?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_prompt = ex

    st.divider()
    st.subheader("Сонгосон topic")
    st.info(st.session_state.last_topics)

    st.subheader("Эх сурвалж (document)")
    st.dataframe(st.session_state.last_sources, use_container_width=True, hide_index=True)

# Чатын түүх харуулах
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Асуулт хүлээж авах
user_input = st.chat_input("Асуултаа англиар бичнэ үү...")
prompt = st.session_state.pending_prompt or user_input
st.session_state.pending_prompt = None

if prompt:
    # Өмнөх ярианы хосуудыг бэлдэх
    history_pairs = []
    msgs = st.session_state.messages
    for i in range(0, len(msgs) - 1, 2):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            history_pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        stream_fn, topics_txt, src_df = generate_response(prompt, history_pairs, mode, cond)
        full_response = st.write_stream(stream_fn())

    cited = set(re.findall(r"\[(d\d{5})\]", full_response))
    src_df["cited"] = src_df["doc_id"].isin(cited)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
    st.session_state.last_topics = topics_txt
    st.session_state.last_sources = src_df
    st.rerun()