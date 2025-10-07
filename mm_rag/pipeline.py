from __future__ import annotations
from typing import List, Optional
from .embed import MultiModalEmbedder
from .retriever import Ingestor, Retriever
from .settings import Settings
from .llm_providers import OllamaVisionProvider, OpenAIVisionProvider

class MMRAGPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = MultiModalEmbedder("clip-ViT-B-32")

    def ingest(self, data_dir: str, index_dir: str):
        ing = Ingestor(self.embedder, text_chunk=self.settings.text_chunk_chars, text_overlap=self.settings.text_chunk_overlap)
        ing.ingest(data_dir, index_dir)

    def answer(self, index_dir: str, question: str, query_images: Optional[List[str]] = None, top_k: int = 6, provider: Optional[str] = None, model: Optional[str] = None) -> str:
        r = Retriever(index_dir, self.embedder)
        hits = r.query(text=question, image_paths=query_images, top_k=top_k)

        provider = (provider or self.settings.provider).lower()
        if provider == "ollama":
            mdl = model or self.settings.ollama_model
            prov = OllamaVisionProvider(base_url=self.settings.ollama_base_url, model=mdl)
        else:
            mdl = model or self.settings.openai_model
            prov = OpenAIVisionProvider(api_base=self.settings.openai_api_base, api_key=self.settings.openai_api_key, model=mdl)

        return prov.generate(question, hits, query_images=query_images)
