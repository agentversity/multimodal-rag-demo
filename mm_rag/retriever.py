from __future__ import annotations
import os
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
from tqdm import tqdm

from .embed import MultiModalEmbedder
from .index import HNSWIndex
from .utils import iter_files, read_text_file, extract_pdf_text, chunk_text, load_image, DocItem

SUPPORTED_TEXT = {".txt", ".md"}
SUPPORTED_IMG = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_PDF = {".pdf"}

class Ingestor:
    def __init__(self, embedder: MultiModalEmbedder, text_chunk: int = 700, text_overlap: int = 80):
        self.embedder = embedder
        self.text_chunk = text_chunk
        self.text_overlap = text_overlap

    def ingest(self, data_dir: str, index_dir: str):
        text_chunks: List[str] = []
        text_metas: List[dict] = []
        img_imgs: List[Image.Image] = []
        img_metas: List[dict] = []

        # Collect paths by type
        paths = list(iter_files(data_dir))
        paths.sort()
        for p in tqdm(paths, desc="Scanning"):
            ext = os.path.splitext(p)[1].lower()
            if ext in SUPPORTED_TEXT:
                try:
                    raw = read_text_file(p)
                except Exception:
                    continue
                chunks = chunk_text(raw, chunk_size=self.text_chunk, overlap=self.text_overlap)
                for j, ch in enumerate(chunks):
                    text_chunks.append(ch)
                    text_metas.append({"kind": "text", "path": p, "chunk": j})
            elif ext in SUPPORTED_PDF:
                try:
                    raw = extract_pdf_text(p)
                except Exception:
                    continue
                chunks = chunk_text(raw, chunk_size=self.text_chunk, overlap=self.text_overlap)
                for j, ch in enumerate(chunks):
                    text_chunks.append(ch)
                    text_metas.append({"kind": "text", "path": p, "chunk": j})
            elif ext in SUPPORTED_IMG:
                try:
                    img = load_image(p)
                    img_imgs.append(img)
                    img_metas.append({"kind": "image", "path": p})
                except Exception:
                    continue

        vectors_list = []
        metas_list = []

        if text_chunks:
            text_vecs = self.embedder.encode_texts(text_chunks)
            for v, m in zip(text_vecs, text_metas):
                vectors_list.append(v)
                metas_list.append(m)

        if img_imgs:
            img_vecs = self.embedder.encode_images(img_imgs)
            for v, m in zip(img_vecs, img_metas):
                vectors_list.append(v)
                metas_list.append(m)

        if not vectors_list:
            raise RuntimeError("No data found to ingest. Put files under the data directory.")

        vectors = np.vstack(vectors_list)
        index = HNSWIndex(dim=vectors.shape[1], space="cosine")
        index.add(vectors, metas_list)
        index.set_query_time_params(ef=128)
        index.save(index_dir)

class Retriever:
    def __init__(self, index_dir: str, embedder: MultiModalEmbedder):
        self.index = HNSWIndex.load(index_dir)
        self.embedder = embedder

    def query(self, text: Optional[str] = None, image_paths: Optional[List[str]] = None, top_k: int = 6):
        images = []
        if image_paths:
            from .utils import load_image
            for p in image_paths:
                try:
                    images.append(load_image(p))
                except Exception:
                    pass
        q = self.embedder.encode_mixed_query(text=text, images=images if images else None)
        dists, metas = self.index.search(q.reshape(1, -1), top_k=top_k)
        # Build DocItems
        items = []
        id_counter = 0
        for m in metas[0]:
            kind = m["kind"]; path = m["path"]
            content = None
            if kind == "text":
                # Re-extract the specific chunk for lightweight context (optional: re-chunk)
                try:
                    ext = os.path.splitext(path)[1].lower()
                    if ext in SUPPORTED_TEXT:
                        raw = read_text_file(path)
                    elif ext in SUPPORTED_PDF:
                        raw = extract_pdf_text(path)
                    else:
                        raw = ""
                    # naive: take the chunk-th segment from a re-chunk
                    all_chunks = chunk_text(raw)
                    idx = int(m.get("chunk", 0))
                    if 0 <= idx < len(all_chunks):
                        content = all_chunks[idx]
                    else:
                        content = raw[:800]
                except Exception:
                    content = None
            items.append(DocItem(id=id_counter, kind=kind, path=path, content=content, extra=m))
            id_counter += 1
        return items
