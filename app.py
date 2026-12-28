"""Streamlit UI (Persian, RTL) for chatting with a book PDF.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import os
import tempfile
from pathlib import Path

import ollama
import streamlit as st

from rag_engine import (
    DEFAULT_LLM,
    KnowledgeBase,
    load_embedder,
    stream_answer,
)
from text_processing import build_chunks_from_pdf

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="چت‌بات کتاب",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

FONT_PATH = Path("assets/Vazirmatn.woff2")  # optional local font file
FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

EXAMPLE_QUESTIONS = [
    "این کتاب درباره‌ی چیست؟",
    "مفهوم اصلی فصل اول را ساده توضیح بده.",
    "مهم‌ترین نکته‌های کتاب کدام‌اند؟",
]


def fa(value: int | float | str) -> str:
    """Convert Latin digits to Persian digits."""
    return str(value).translate(FA_DIGITS)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def font_face_css() -> str:
    """Embed Vazirmatn if the file exists; otherwise rely on system fonts."""
    if not FONT_PATH.exists():
        return ""
    data = base64.b64encode(FONT_PATH.read_bytes()).decode()
    return (
        "@font-face{font-family:'Vazirmatn';font-weight:100 900;"
        f"src:url(data:font/woff2;base64,{data}) format('woff2');}}"
    )


STYLE = """
<style>
%FONT_FACE%
:root{
  --ink:#1b2a41; --muted:#5f6c7b; --line:#dfe5e8; --paper:#ffffff;
  --teal:#0e7c86; --teal-soft:#e4f2f3; --gold:#c58b1a; --gold-soft:#fbf3df;
}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
button, input, textarea, select, label, p, li, h1, h2, h3, h4{
  font-family:'Vazirmatn','Vazir','IRANSans','Segoe UI',Tahoma,sans-serif !important;
}
.stApp{direction:rtl;}
[data-testid="stMainBlockContainer"]{max-width:860px; margin:0 auto; padding-top:1.6rem;}
.stMarkdown, [data-testid="stChatMessageContent"], [data-testid="stSidebar"] *{
  text-align:right;
}
pre, code{direction:ltr; text-align:left;}
#MainMenu, footer, .stDeployButton{display:none;}
header[data-testid="stHeader"]{background:transparent;}

/* Page header: one ink-colored band with a teal edge on the reading side */
.page-head{
  background:var(--ink); color:#fff; border-radius:14px; padding:1.3rem 1.6rem;
  border-right:8px solid var(--teal); margin-bottom:1.4rem;
}
.page-head .title{font-size:1.65rem; font-weight:800; line-height:1.6; color:#fff;}
.page-head .sub{font-size:.95rem; color:#c9d4dc; line-height:1.9; margin-top:.2rem;}

/* Chat bubbles */
[data-testid="stChatMessage"]{
  background:var(--paper); border:1px solid var(--line); border-radius:12px;
  padding:.9rem 1.1rem; margin-bottom:.7rem; line-height:2;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  background:var(--teal-soft); border-color:#c6e1e3;
}
[data-testid="stChatInput"] textarea{direction:rtl; text-align:right;}

/* Sidebar book card */
.book-card{background:var(--teal-soft); border-radius:10px; padding:.8rem .9rem; margin:.4rem 0 .8rem;}
.book-card .name{font-weight:700; color:var(--ink); word-break:break-word; line-height:1.8;}

/* Empty state */
.empty{border:1.5px dashed var(--line); border-radius:12px; padding:1.4rem 1.6rem; background:var(--paper);}
.empty h3{margin:0 0 .6rem; font-size:1.15rem; color:var(--ink);}
.empty ol{margin:0; padding-right:1.2rem; color:var(--muted); line-height:2.2;}
</style>
"""
st.markdown(STYLE.replace("%FONT_FACE%", font_face_css()), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# State and cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="در حال بارگذاری مدل جستجو…")
def get_embedder():
    return load_embedder()


def init_state() -> None:
    defaults = {
        "messages": [],
        "kb": None,
        "signature": None,
        "uploader_nonce": 0,
        "kb_checked": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    if not st.session_state.kb_checked:
        st.session_state.kb = KnowledgeBase.load()
        st.session_state.kb_checked = True


init_state()
embedder = get_embedder()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_pdf(uploaded) -> None:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        with st.status("در حال آماده‌سازی کتاب…", expanded=True) as status:
            st.write("استخراج و پاک‌سازی متن")
            chunks = build_chunks_from_pdf(tmp_path)

            st.write(f"ساخت نمایه‌ی جستجو از {fa(len(chunks))} بخش")
            bar = st.progress(0.0)
            kb = KnowledgeBase.build(
                uploaded.name,
                chunks,
                embedder,
                on_progress=lambda done, total: bar.progress(done / total),
            )
            kb.save()
            status.update(label="کتاب آماده است", state="complete", expanded=False)

        st.session_state.kb = kb
        st.session_state.signature = f"{uploaded.name}_{uploaded.size}"
    except ValueError:
        st.error("متنی از این فایل استخراج نشد. فایل باید متن قابل انتخاب داشته باشد، نه تصویر اسکن‌شده.")
    except Exception as exc:
        st.error(f"پردازش فایل انجام نشد: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def remove_book() -> None:
    KnowledgeBase.delete()
    st.session_state.kb = None
    # تاریخچه چت پاک نمی‌شود
    st.session_state.signature = None
    st.session_state.uploader_nonce += 1


def ask_example(question: str) -> None:
    st.session_state.pending_question = question


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📁 کتاب")

    uploaded_file = st.file_uploader(
        "فایل PDF را اینجا بیندازید",
        type=["pdf"],
        key=f"uploader_{st.session_state.uploader_nonce}",
        help="PDF باید متن قابل انتخاب داشته باشد. فایل‌های اسکن‌شده پشتیبانی نمی‌شوند.",
    )
    if uploaded_file is not None:
        signature = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.signature != signature:
            ingest_pdf(uploaded_file)
            st.rerun()

    kb: KnowledgeBase | None = st.session_state.kb
    if kb is not None:
        st.markdown(
            f"""<div class="book-card">
                  <div class="name">📘 {html.escape(kb.source_name)}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    col_clear, col_remove = st.columns(2)
    col_clear.button("پاک کردن گفتگو", on_click=lambda: st.session_state.update(messages=[]), use_container_width=True)
    col_remove.button("حذف کتاب", on_click=remove_book, disabled=kb is None, use_container_width=True)


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.markdown(
    """<div class="page-head">
         <div class="title">چت‌بات کتاب</div>
         <div class="sub">از کتاب خود سوال بپرسید؛ پاسخ‌ها فقط از متن کتاب استخراج می‌شوند.</div>
       </div>""",
    unsafe_allow_html=True,
)


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, ollama.ResponseError):
        return f"مدل «{DEFAULT_LLM}» پیدا نشد. با دستور `ollama pull {DEFAULT_LLM}` آن را نصب کنید."
    if isinstance(exc, ConnectionError):
        return "به Ollama وصل نشدم. برنامه‌ی Ollama را اجرا کنید و دوباره امتحان کنید."
    return f"تولید پاسخ انجام نشد: {exc}"


# 1. اول همیشه تاریخچه چت را نمایش بده (چه کتاب باشد چه نباشد)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 2. اگر کتابی وجود ندارد، پیام راهنما را نشان بده
if kb is None:
    st.markdown(
        """<div class="empty">
             <h3>برای شروع، کتاب خود را اضافه کنید</h3>
             <ol>
               <li>از منوی کناری یک فایل PDF انتخاب کنید.</li>
               <li>چند لحظه صبر کنید تا متن کتاب آماده شود.</li>
               <li>سوال خود را بنویسید.</li>
             </ol>
           </div>""",
        unsafe_allow_html=True,
    )

# 3. اگر کتاب وجود دارد، کادر چت و نمونه سوال‌ها را نشان بده
else:
    if not st.session_state.messages:
        st.caption("نمونه سوال‌ها")
        for example in EXAMPLE_QUESTIONS:
            st.button(example, on_click=ask_example, args=(example,), key=f"ex_{example}")

    typed = st.chat_input("سوال خود را درباره‌ی کتاب بنویسید…")
    question = typed or st.session_state.pop("pending_question", None)

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("در حال جستجو در کتاب…"):
                    hits = kb.search(question, embedder, top_k=4) 
                answer = st.write_stream(stream_answer(DEFAULT_LLM, question, hits))
            except Exception as exc:
                st.error(friendly_error(exc))
            else:
                st.session_state.messages.append({"role": "assistant", "content": answer})