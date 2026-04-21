"""
Embedding Service.
Wraps SentenceTransformers for generating document embeddings.
"""

from typing import List
from sentence_transformers import SentenceTransformer
from utils.config import settings
import logging

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Singleton wrapper around the SentenceTransformer model."""

    _instance = None
    _model: SentenceTransformer = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
            cls._model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("Embedding model loaded successfully.")
        return cls._instance

    def encode(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of text strings.

        Args:
            texts: List of text chunks to embed.

        Returns:
            List of embedding vectors as float lists.
        """
        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            show_progress_bar=False,
            batch_size=32,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )
        return embeddings.tolist()

    def encode_single(self, text: str) -> List[float]:
        """Generate embedding for a single text string."""
        return self.encode([text])[0]
