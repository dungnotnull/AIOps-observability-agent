"""
HuggingFace Model Manager — lazy loading with local cache and idle unload.

Manages:
  - BAAI/bge-large-en-v1.5           (text embedding / retrieval)
  - facebook/bart-large-cnn          (abstractive summarization)
  - sentence-transformers/all-MiniLM-L6-v2  (fast sentence similarity)
  - Salesforce/codet5p-770m          (code/log understanding)
  - BAAI/bge-reranker-large          (cross-encoder reranking)
"""

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MODEL_REGISTRY: dict[str, dict] = {
    "text_embedding": {
        "model_id": "BAAI/bge-large-en-v1.5",
        "task": "feature-extraction",
        "description": "High-quality text embeddings for incident similarity search",
    },
    "summarization": {
        "model_id": "facebook/bart-large-cnn",
        "task": "summarization",
        "description": "Abstractive summarization of incident reports",
    },
    "sentence_similarity": {
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
        "task": "feature-extraction",
        "description": "Fast sentence embeddings for runbook template retrieval",
    },
    "code_analysis": {
        "model_id": "Salesforce/codet5p-770m",
        "task": "text2text-generation",
        "description": "Code-aware encoder for log/config snippet understanding",
    },
    "reranking": {
        "model_id": "BAAI/bge-reranker-large",
        "task": "text-classification",
        "description": "Cross-encoder reranking for retrieved runbook candidates",
    },
}

IDLE_UNLOAD_SECONDS = 600  # Unload models idle for > 10 minutes


class HFModelManager:
    """
    Lazy-loading HuggingFace model manager.

    Models are downloaded on first use and cached in ./models/.
    Idle models are unloaded after IDLE_UNLOAD_SECONDS to free GPU/RAM.
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        cache_dir = Path(__file__).parent.parent / "models"
        cache_dir.mkdir(exist_ok=True)
        self.cache_dir = str(cache_dir)

        self._pipelines: dict[str, Any] = {}
        self._last_used: dict[str, float] = {}

    def _load_pipeline(self, model_key: str):
        """Load a HuggingFace pipeline for the given model key."""
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key: {model_key}. Available: {list(MODEL_REGISTRY)}")

        spec = MODEL_REGISTRY[model_key]
        model_id = spec["model_id"]
        task = spec["task"]

        logger.info("Loading HuggingFace model: %s (%s)", model_id, task)
        try:
            from transformers import pipeline
            import torch
            device = 0 if torch.cuda.is_available() else -1
            pipe = pipeline(
                task,
                model=model_id,
                device=device,
                model_kwargs={"cache_dir": self.cache_dir},
            )
            self._pipelines[model_key] = pipe
            self._last_used[model_key] = time.time()
            logger.info("Model loaded: %s on device %s", model_id, "GPU" if device == 0 else "CPU")
            return pipe
        except Exception as exc:
            logger.error("Failed to load model %s: %s", model_id, exc)
            raise

    def _get_pipeline(self, model_key: str):
        """Get or load a pipeline, updating last-used timestamp."""
        if model_key not in self._pipelines:
            self._load_pipeline(model_key)
        self._last_used[model_key] = time.time()
        return self._pipelines[model_key]

    def unload_idle(self):
        """Unload models that haven't been used recently."""
        now = time.time()
        to_unload = [
            key for key, last in self._last_used.items()
            if now - last > IDLE_UNLOAD_SECONDS
        ]
        for key in to_unload:
            del self._pipelines[key]
            del self._last_used[key]
            logger.info("Unloaded idle model: %s", key)

    # ── Public inference methods ──────────────────────────────────────────────

    def embed_text(self, text: str, model_key: str = "text_embedding") -> np.ndarray | None:
        """
        Embed text using the specified embedding model.

        Returns a 1D numpy array of floats, normalized to unit length.
        """
        if not text or not text.strip():
            return None
        try:
            pipe = self._get_pipeline(model_key)
            # HuggingFace feature-extraction returns nested lists: [[[token1_dim1, ...]]]
            output = pipe(text[:512], truncation=True)
            if isinstance(output, list):
                arr = np.array(output)
                # Mean-pool token embeddings if needed
                if arr.ndim == 3:
                    arr = arr[0].mean(axis=0)
                elif arr.ndim == 2:
                    arr = arr.mean(axis=0)
                elif arr.ndim == 1:
                    pass
                # Normalize to unit vector
                norm = np.linalg.norm(arr)
                return arr / (norm + 1e-8)
        except Exception as exc:
            logger.warning("Embedding failed for model %s: %s", model_key, exc)
        return None

    def batch_embed(self, texts: list[str], model_key: str = "text_embedding") -> np.ndarray | None:
        """Embed a list of texts. Returns (N, dim) array."""
        if not texts:
            return None
        try:
            pipe = self._get_pipeline(model_key)
            outputs = pipe(texts, truncation=True, padding=True, batch_size=8)
            embeddings = []
            for output in outputs:
                arr = np.array(output)
                if arr.ndim == 3:
                    arr = arr[0].mean(axis=0)
                elif arr.ndim == 2:
                    arr = arr.mean(axis=0)
                norm = np.linalg.norm(arr)
                embeddings.append(arr / (norm + 1e-8))
            return np.array(embeddings)
        except Exception as exc:
            logger.warning("Batch embedding failed: %s", exc)
            return None

    def summarize(self, text: str, max_length: int = 150, min_length: int = 30) -> str:
        """Summarize text using BART-large-CNN."""
        if not text or not text.strip():
            return ""
        try:
            pipe = self._get_pipeline("summarization")
            # BART max input is 1024 tokens
            truncated = text[:3000]
            result = pipe(
                truncated,
                max_length=max_length,
                min_length=min_length,
                do_sample=False,
            )
            return result[0]["summary_text"] if result else ""
        except Exception as exc:
            logger.warning("Summarization failed: %s", exc)
            return text[:max_length]

    def analyze_code(self, code_snippet: str, instruction: str = "Explain this code:") -> str:
        """Analyze a code or log snippet with CodeT5+."""
        if not code_snippet:
            return ""
        try:
            pipe = self._get_pipeline("code_analysis")
            input_text = f"{instruction}\n{code_snippet[:1000]}"
            result = pipe(input_text, max_new_tokens=200)
            return result[0]["generated_text"] if result else ""
        except Exception as exc:
            logger.warning("Code analysis failed: %s", exc)
            return ""

    def rerank(
        self, query: str, candidates: list[str], top_k: int = 3
    ) -> list[tuple[float, str]]:
        """
        Rerank candidates using BGE cross-encoder.

        Returns list of (score, text) sorted by relevance desc.
        """
        if not candidates:
            return []
        try:
            pipe = self._get_pipeline("reranking")
            pairs = [[query, c] for c in candidates]
            scores = pipe(pairs, function_to_apply="sigmoid")
            ranked = [(s["score"], c) for s, c in zip(scores, candidates)]
            ranked.sort(key=lambda x: x[0], reverse=True)
            return ranked[:top_k]
        except Exception as exc:
            logger.warning("Reranking failed: %s", exc)
            return [(0.0, c) for c in candidates[:top_k]]

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embedding vectors."""
        dot = float(np.dot(emb1, emb2))
        norm = float(np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return dot / (norm + 1e-8)

    def list_loaded_models(self) -> list[str]:
        return list(self._pipelines.keys())

    def get_model_info(self, model_key: str) -> dict:
        spec = MODEL_REGISTRY.get(model_key, {})
        return {
            "model_id": spec.get("model_id", "unknown"),
            "task": spec.get("task", "unknown"),
            "description": spec.get("description", ""),
            "loaded": model_key in self._pipelines,
            "last_used": self._last_used.get(model_key),
        }
