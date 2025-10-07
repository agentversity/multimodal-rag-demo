from __future__ import annotations
import os, io, json, base64, re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Iterable, Tuple
from PIL import Image

TEXT_EXTS = {".txt", ".md"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PDF_EXTS = {".pdf"}

def iter_files(root: str) -> Iterable[str]:
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            yield os.path.join(dirpath, fn)

def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def image_to_base64(img: Image.Image, format: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=format)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def file_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def normalize_whitespace(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 80) -> List[str]:
    text = text.replace("\r\n", "\n")
    words = text.split()
    chunks = []
    cur = []
    length = 0
    for w in words:
        cur.append(w)
        length += len(w) + 1
        if length >= chunk_size:
            chunk = " ".join(cur).strip()
            if chunk:
                chunks.append(chunk)
            # prepare next chunk with overlap
            overlap_words = " ".join(cur)[-overlap:].split()
            cur = overlap_words
            length = sum(len(x) + 1 for x in cur)
    if cur:
        chunk = " ".join(cur).strip()
        if chunk:
            chunks.append(chunk)
    return chunks

def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_pdf_text(path: str) -> str:
    # Simple text layer extraction via PyMuPDF (fitz)
    import fitz
    text = []
    with fitz.open(path) as doc:
        for page in doc:
            t = page.get_text()
            if t:
                text.append(t)
    return "\n".join(text)

@dataclass
class DocItem:
    id: int
    kind: str  # "text" | "image"
    path: str
    content: Optional[str] = None  # only for text
    extra: Optional[Dict[str, Any]] = None

def build_prompt(query: str, snippets: List[DocItem]) -> str:
    # Create a compact, grounded prompt with inline citations
    lines = []
    lines.append("You are a helpful assistant. Answer using the retrieved context. If something is unknown, say so.")
    lines.append("Cite sources inline like [file:line] using the provided metadata. Be concise.\n")
    lines.append("User question:")
    lines.append(query.strip())
    lines.append("\nRetrieved context:")
    for i, s in enumerate(snippets, 1):
        if s.kind == "text":
            content = (s.content or "").strip().replace("\n", " ")
            content = content[:1000]  # keep prompt light
            lines.append(f"[{i}] ({os.path.relpath(s.path)}): {content}")
        elif s.kind == "image":
            lines.append(f"[{i}] (image) {os.path.relpath(s.path)}")
    lines.append("\nInstructions: Use the context above. Mention images if they inform your answer. Add inline citations like [data/text/solar_notes.txt].")
    return "\n".join(lines)
