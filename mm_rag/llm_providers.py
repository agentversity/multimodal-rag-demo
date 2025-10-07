from __future__ import annotations
import os, base64, json
from typing import List, Optional, Dict, Any
import requests
from PIL import Image

from .utils import image_to_base64, file_to_base64, build_prompt, DocItem

class LLMProvider:
    def generate(self, query: str, snippets: List[DocItem], query_images: Optional[List[str]] = None) -> str:
        raise NotImplementedError

class OllamaVisionProvider(LLMProvider):
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2-vision"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, query: str, snippets: List[DocItem], query_images: Optional[List[str]] = None) -> str:
        prompt = build_prompt(query, snippets)
        # Gather retrieved images (and optionally the query image) as base64
        images_b64: List[str] = []
        for s in snippets:
            if s.kind == "image":
                try:
                    b64 = file_to_base64(s.path)
                    images_b64.append(b64)
                except Exception:
                    pass
        if query_images:
            for p in query_images:
                try:
                    images_b64.append(file_to_base64(p))
                except Exception:
                    pass

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": images_b64 if images_b64 else None
                }
            ],
            "stream": False
        }
        # Remove None fields to be safe
        if payload["messages"][0]["images"] is None:
            del payload["messages"][0]["images"]

        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        # Ollama /api/chat returns {"message": {"role": "...", "content": "..."}, ...}
        if isinstance(data, dict) and "message" in data and "content" in data["message"]:
            return data["message"]["content"]
        # Fallbacks
        if "response" in data:
            return data["response"]
        # Unknown shape
        return json.dumps(data, indent=2)

class OpenAIVisionProvider(LLMProvider):
    """
    Uses an OpenAI-compatible Chat Completions endpoint that accepts multimodal messages.
    Combines text prompt + any images (retrieved or query) via data URLs.
    """
    def __init__(self, api_base: str, api_key: str, model: str = "gpt-4o-mini"):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model

    def generate(self, query: str, snippets: List[DocItem], query_images: Optional[List[str]] = None) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        # Build content blocks
        content_blocks: List[Dict[str, Any]] = [{"type": "text", "text": build_prompt(query, snippets)}]

        # Add retrieved images
        for s in snippets:
            if s.kind == "image":
                try:
                    b64 = file_to_base64(s.path)
                    data_url = f"data:image/png;base64,{b64}"
                    content_blocks.append({"type": "image_url", "image_url": {"url": data_url}})
                except Exception:
                    pass

        # Add any query images
        if query_images:
            for p in query_images:
                try:
                    b64 = file_to_base64(p)
                    data_url = f"data:image/png;base64,{b64}"
                    content_blocks.append({"type": "image_url", "image_url": {"url": data_url}})
                except Exception:
                    pass

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content_blocks}],
            "temperature": 0.2
        }
        url = f"{self.api_base}/chat/completions"
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            return json.dumps(data, indent=2)
