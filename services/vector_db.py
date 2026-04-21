"""
Vector Database Service.
Manages ChromaDB for persistent storage and retrieval of compliance rules.
"""

import chromadb
from typing import List, Dict, Any, Optional
from services.embedding import EmbeddingService
from models.schemas import RetrievedRule
from utils.config import settings
import logging
import os

logger = logging.getLogger(__name__)


class VectorDBService:
    """Manages ChromaDB collection for compliance rule storage and retrieval."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
            cls._client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
            cls._collection = cls._client.get_or_create_collection(
                name=settings.CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
            cls._embedder = EmbeddingService()
            logger.info(
                f"ChromaDB initialized. Collection '{settings.CHROMA_COLLECTION_NAME}' "
                f"has {cls._collection.count()} documents."
            )
        return cls._instance

    def add_documents(
        self,
        chunks: List[str],
        source_filename: str,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> int:
        """
        Embed and store document chunks in the vector database.

        Args:
            chunks: List of text chunks to store.
            source_filename: Name of the source file.
            metadatas: Optional metadata for each chunk.

        Returns:
            Number of chunks stored.
        """
        if not chunks:
            return 0

        embeddings = self._embedder.encode(chunks)
        ids = [f"{source_filename}_chunk_{i}" for i in range(len(chunks))]

        if metadatas is None:
            metadatas = [
                {"source": source_filename, "chunk_index": i}
                for i in range(len(chunks))
            ]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )

        logger.info(f"Stored {len(chunks)} chunks from '{source_filename}'")
        return len(chunks)

    def query(self, text: str, n_results: int = None, target_region: str = None) -> List[RetrievedRule]:
        """
        Retrieve the most relevant compliance rules for a given text.

        Args:
            text: The text to search for.
            n_results: Number of results to return.

        Returns:
            List of RetrievedRule objects with text, source, and similarity score.
        """
        if n_results is None:
            n_results = settings.MAX_RETRIEVAL_RESULTS

        # Check if collection has any documents
        if self._collection.count() == 0:
            logger.warning("Vector DB is empty. No compliance rules to retrieve.")
            return []

        query_embedding = self._embedder.encode_single(text)

        where_clause = None
        if target_region and target_region != "Global (ICH)":
            where_clause = {
                "$or": [
                    {"region": "Global (ICH)"},
                    {"region": target_region}
                ]
            }

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self._collection.count()),
            include=["documents", "metadatas", "distances"],
            where=where_clause
        )

        retrieved_rules: List[RetrievedRule] = []
        if results and results["documents"]:
            for doc, meta, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                # ChromaDB cosine distance: 0 = identical, 2 = opposite
                # Convert to similarity score: 1 - (distance / 2)
                similarity = 1.0 - (distance / 2.0)
                retrieved_rules.append(RetrievedRule(
                    text=doc,
                    source=meta.get("source", "unknown"),
                    similarity_score=round(similarity, 4),
                    metadata=meta
                ))

        return retrieved_rules

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the current collection."""
        return {
            "collection_name": settings.CHROMA_COLLECTION_NAME,
            "total_documents": self._collection.count(),
            "persist_directory": settings.CHROMA_PERSIST_DIR
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all unique source documents in the collection with chunk counts."""
        if self._collection.count() == 0:
            return []

        # Get all metadata to find unique sources
        all_data = self._collection.get(include=["metadatas"])
        source_counts: Dict[str, int] = {}

        for meta in all_data.get("metadatas", []):
            source = meta.get("source", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1

        documents = []
        for source, count in source_counts.items():
            documents.append({
                "filename": source,
                "chunks": count
            })

        return documents

    def delete_document(self, source_filename: str) -> int:
        """
        Delete all chunks belonging to a specific source document.

        Args:
            source_filename: The filename to delete.

        Returns:
            Number of chunks deleted.
        """
        if self._collection.count() == 0:
            return 0

        # Find all IDs matching this source
        all_data = self._collection.get(include=["metadatas"])
        ids_to_delete = []

        for doc_id, meta in zip(all_data["ids"], all_data["metadatas"]):
            if meta.get("source") == source_filename:
                ids_to_delete.append(doc_id)

        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            logger.info(
                f"Deleted {len(ids_to_delete)} chunks for '{source_filename}'"
            )

        return len(ids_to_delete)

    def clear_collection(self):
        """Clear all documents from the collection (for testing/reset)."""
        self._client.delete_collection(settings.CHROMA_COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("Collection cleared.")
