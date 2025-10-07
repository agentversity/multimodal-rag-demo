from __future__ import annotations
from typing import List, Optional, Union
import numpy as np
from PIL import Image

# We use sentence-transformers' CLIP model to get a shared text+image embedding space
# This allows cross-modal retrieval (text->image and image->text).
class MultiModalEmbedder:
    def __init__(self, model_name: str = "clip-ViT-B-32", device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_texts(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        embs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=normalize, batch_size=32, show_progress_bar=False)
        return embs

    def encode_images(self, images: List[Image.Image], normalize: bool = True) -> np.ndarray:
        embs = self.model.encode(images, convert_to_numpy=True, normalize_embeddings=normalize, batch_size=16, show_progress_bar=False)
        return embs

    def encode_mixed_query(self, text: Optional[str] = None, images: Optional[List[Image.Image]] = None) -> np.ndarray:
        vecs = []
        if text and text.strip():
            vecs.append(self.encode_texts([text.strip()])[0])
        if images:
            vecs.append(self.encode_images(images)[0])
        if not vecs:
            raise ValueError("No query content provided (text or images).")
        v = np.mean(vecs, axis=0)
        # Already normalized by the model; re-normalize for safety
        v = v / (np.linalg.norm(v) + 1e-10)
        return v
