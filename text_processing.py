"""Text extraction, cleaning and chunking for Persian/English book PDFs.

Public entry point: build_chunks_from_pdf(path) -> list[dict]
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pymupdf

# ---------------------------------------------------------------------------
# Constants and precompiled patterns
# ---------------------------------------------------------------------------
ZWNJ = "\u200c"  # zero-width non-joiner (Persian half-space)

# Suffixes that must be attached to the previous word with a half-space
SUFFIXES = r"(?:ها|های|هایی|ای|ایی|ام|ات|اش|ایم|اید|اند|تر|ترین|نویسی|یابد|یابند|دهد|دهند)"
NUM = r"[0-9۰-۹]+"  # Latin or Persian digits

HEADING = re.compile(rf"^(فصل\s+\S+|chapter\s+\S+|{NUM}\.{NUM}(?:\s|$))", re.I)
CHAPTER = re.compile(r"^(فصل\s+\S+|chapter\s+\S+)", re.I)
SECTION = re.compile(rf"^{NUM}\.{NUM}\s")
LIST_ITEM = re.compile(rf"^{NUM}\.\s")
BARE_NUMBER = re.compile(rf"^{NUM}\.(?:{NUM})?$")
SENTENCE_END = re.compile(r"[.:؟!?»”\"]$")

# "2.1" left alone on a line is re-attached to the title that follows it
DETACHED_NUMBER = (re.compile(rf"(?m)^({NUM}\.{NUM})\s*\n\s*"), r"\1 ")

# Rules applied to Persian text at *real* line breaks (not same-line fragments)
_PERSIAN_LINEBREAK_RULES = [
    (re.compile(r"(?m)^([آ-ی])\n(?=[آ-ی])"), r"\1"),            # lone letter on its own line
    (re.compile(rf"(\S)\n(?={SUFFIXES}\b)"), rf"\1{ZWNJ}"),       # suffix wrapped to next line
    (re.compile(r"\b(ن?می)\n(?=\S)"), rf"\1{ZWNJ}"),              # verb prefix "می/نمی" wrapped
    DETACHED_NUMBER,
]

# Normalisation rules: punctuation spacing and missing half-spaces
_PERSIAN_NORMALIZE_RULES = [
    (re.compile(r"[ \t]+([،؛؟!.:])(?=[\sآ-ی]|$)"), r"\1"),       # no space before punctuation
    (re.compile(r"([،؛؟!.:])(?=[آ-ی])"), r"\1 "),                # space after punctuation
    (re.compile(r"(?<![آ-ی])(ن?می) (?=[آ-ی]{2})"), rf"\1{ZWNJ}"),
    (re.compile(r"(?<=[آ-ی]) (ها|های|هایی|ای)(?![آ-ی])"), rf"{ZWNJ}\1"),
    (re.compile(r"(?<=[آ-ی]) (شده|شدن|شود|شوند|دار)(?![آ-ی])"), rf"{ZWNJ}\1"),
    (re.compile(r"[ \t]+"), " "),                                 # collapse spaces
]

_ARABIC_TO_PERSIAN = {ord("ي"): "ی", ord("ك"): "ک"}


# ---------------------------------------------------------------------------
# Language helpers
# ---------------------------------------------------------------------------
def is_persian(text: str) -> bool:
    """Return True when Persian/Arabic letters outnumber Latin letters."""
    fa = len(re.findall(r"[\u0600-\u06FF]", text))
    en = len(re.findall(r"[A-Za-z]", text))
    return fa >= en


def is_fa_letter(ch: str) -> bool:
    return bool(ch) and "\u0600" <= ch <= "\u06ff" and ch.isalpha()


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------
def block_to_text(block: dict) -> str:
    """Rebuild the text of one PyMuPDF block.

    Word often splits a single word on a half-space into separate same-line
    fragments (e.g. "بیش" + "برازش"). Fragments on the same baseline are
    re-joined using their x-coordinates: a tiny gap means ZWNJ, a larger gap
    means a normal space.
    """
    out = ""
    prev = None  # (text, baseline_y, x0, x1)
    for line in block["lines"]:
        spans = line["spans"]
        if not spans:
            continue
        text = "".join(s["text"] for s in spans)
        if not text:
            continue

        baseline = spans[0]["origin"][1]
        x0, _, x1, _ = line["bbox"]

        if prev is not None:
            prev_text, prev_baseline, prev_x0, prev_x1 = prev
            if abs(baseline - prev_baseline) < 2.0:  # same visual line
                gap = max(x0 - prev_x1, prev_x0 - x1)
                if prev_text[-1].isspace() or text[0].isspace():
                    sep = ""
                elif is_fa_letter(prev_text[-1]) and is_fa_letter(text[0]):
                    sep = ZWNJ if gap < 1.5 else " "
                else:
                    sep = ""
            else:
                sep = "\n"
            out += sep

        out += text
        prev = (text, baseline, x0, x1)
    return out


def extract_pages(path: str | Path) -> list[str]:
    """Return one string per page; blocks are separated by a blank line."""
    pages = []
    with pymupdf.open(path) as doc:
        for page in doc:
            # flags=0 disables ligature preservation, which fixes the broken
            # "لا" glyph in Persian PDFs.
            blocks = page.get_text("dict", flags=0)["blocks"]
            texts = [block_to_text(b) for b in blocks if b["type"] == 0]
            pages.append("\n\n".join(t for t in texts if t.strip()))
    return pages


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def join_lines(text: str) -> str:
    """Join lines broken in the middle of a paragraph.

    Headings and list items stay on their own lines.
    """
    out: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            out.append("")
            continue

        prev = out[-1] if out else ""

        # A bare number ("1." or "2.1") belongs to the text that follows it
        if prev and BARE_NUMBER.match(prev):
            out[-1] = f"{prev} {line}"
            continue

        joinable = (
            prev
            and not HEADING.match(line)
            and not HEADING.match(prev)
            and not SENTENCE_END.search(prev)
            and not LIST_ITEM.match(line)
        )
        if joinable:
            out[-1] = f"{prev} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def normalize_fa(text: str) -> str:
    """Normalise Persian characters, punctuation spacing and half-spaces."""
    text = text.translate(_ARABIC_TO_PERSIAN)  # Arabic yeh/kaf -> Persian
    text = text.replace("\u0640", "")          # remove tatweel (kashida)
    for pattern, repl in _PERSIAN_NORMALIZE_RULES:
        text = pattern.sub(repl, text)
    return text


def clean_persian(text: str) -> str:
    for pattern, repl in _PERSIAN_LINEBREAK_RULES:
        text = pattern.sub(repl, text)
    return normalize_fa(join_lines(text))


def clean_english(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)           # ligatures: ﬁ -> fi
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)   # learn-\ning -> learning
    text = DETACHED_NUMBER[0].sub(DETACHED_NUMBER[1], text)
    text = join_lines(text)
    return re.sub(r"[ \t]+", " ", text)


def clean_page(text: str) -> str:
    """Clean one page; the language is detected per block, not per page."""
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]

    # Attach bare numbers ("2.1") that ended up in a block of their own
    merged: list[str] = []
    for block in blocks:
        if merged and BARE_NUMBER.match(merged[-1].strip()):
            merged[-1] = f"{merged[-1].strip()} {block}"
        else:
            merged.append(block)

    parts = [clean_persian(b) if is_persian(b) else clean_english(b) for b in merged]
    return "\n".join(p for p in parts if p.strip())


# ---------------------------------------------------------------------------
# Structure and chunking
# ---------------------------------------------------------------------------
def split_sections(text: str) -> list[dict]:
    """Split the book into sections tagged with their chapter and section titles."""
    chapter, section = "", ""
    buffer: list[str] = []
    sections: list[dict] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append({"chapter": chapter, "section": section, "text": body})
        buffer.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if CHAPTER.match(stripped):
            flush()
            chapter, section = stripped, ""
        elif SECTION.match(stripped):
            flush()
            section = stripped
        else:
            buffer.append(line)
    flush()
    return sections


def make_chunks(sections: list[dict], max_chars: int = 800, overlap_paras: int = 1) -> list[dict]:
    """Pack paragraphs into chunks of roughly `max_chars` characters.

    Consecutive chunks of the same section share `overlap_paras` paragraphs so
    that answers spanning a chunk boundary are not lost.
    """
    chunks: list[dict] = []

    def emit(sec: dict, paras: list[str]) -> None:
        header = " | ".join(x for x in (sec["chapter"], sec["section"]) if x)
        body = "\n".join(paras)
        chunks.append({
            "id": len(chunks),
            "lang": "fa" if is_persian(body) else "en",
            "chapter": sec["chapter"],
            "section": sec["section"],
            "text": f"{header}\n{body}" if header else body,
        })

    for sec in sections:
        paras = [p.strip() for p in sec["text"].split("\n") if p.strip()]
        current: list[str] = []
        length = 0
        has_new = False  # True once the current chunk holds paragraphs not yet emitted

        for para in paras:
            if has_new and length + len(para) > max_chars:
                emit(sec, current)
                current = current[-overlap_paras:] if overlap_paras else []
                length = sum(len(p) for p in current)
                has_new = False
            current.append(para)
            length += len(para)
            has_new = True

        if has_new:
            emit(sec, current)

    return chunks


def build_chunks_from_pdf(path: str | Path, max_chars: int = 800, overlap_paras: int = 1) -> list[dict]:
    """Full pipeline: PDF -> cleaned text -> sections -> chunks."""
    pages = [clean_page(t) for t in extract_pages(path)]
    sections = split_sections("\n".join(pages))
    return make_chunks(sections, max_chars=max_chars, overlap_paras=overlap_paras)
