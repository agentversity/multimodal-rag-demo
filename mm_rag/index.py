from __future__ import annotations
import os, json
from typing import List, Dict, Optional, Tuple
import numpy as np

class HNSWIndex:
    def __init__(self, dim: int, space: str = "cosine"):
        import hnswlib  # lazy import
        self.dim = dim
        self.space = space
        self.index = hnswlib.Index(space=space, dim=dim)
        self.initialized = False
        self._ids: List[int] = []
        self._meta: List[Dict] = []

    def add(self, vectors: np.ndarray, metas: List[Dict]):
        assert len(vectors.shape) == 2 and vectors.shape[1] == self.dim
        num = vectors.shape[0]
        if not self.initialized:
            # M=64: graph degree; efC=200: build quality/speed tradeoff
            self.index.init_index(max_elements=num, ef_construction=200, M=64)
            self.initialized = True
        else:
            cur = self.index.get_max_elements()
            need = cur + num
            self.index.resize_index(need)
        ids = list(range(len(self._ids), len(self._ids) + num))
        self.index.add_items(vectors, ids)
        self._ids.extend(ids)
        self._meta.extend(metas)

    def set_query_time_params(self, ef: int = 128):
        self.index.set_ef(ef)

    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        self.index.save_index(os.path.join(folder, "hnsw.index"))
        # save metadata
        with open(os.path.join(folder, "meta.jsonl"), "w", encoding="utf-8") as f:
            for m in self._meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        # Save dim/space
        with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"dim": self.dim, "space": self.space}, f)

    @classmethod
    def load(cls, folder: str) -> "HNSWIndex":
        import hnswlib
        with open(os.path.join(folder, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        dim = cfg["dim"]; space = cfg.get("space", "cosine")
        index = cls(dim=dim, space=space)
        index.index.load_index(os.path.join(folder, "hnsw.index"))
        index.initialized = True
        # load meta
        metas: List[Dict] = []
        with open(os.path.join(folder, "meta.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                metas.append(json.loads(line))
        index._meta = metas
        index._ids = list(range(len(metas)))
        return index

    def search(self, vectors: np.ndarray, top_k: int = 6) -> Tuple[np.ndarray, List[List[Dict]]]:
        labels, dists = self.index.knn_query(vectors, k=top_k)
        all_metas: List[List[Dict]] = []
        for row in labels:
            metas = [self._meta[i] for i in row]
            all_metas.append(metas)
        return dists, all_metas
