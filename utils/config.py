"""
Configuration module for the AI Regulatory Compliance Assistant.
All environment-driven settings are centralized here.
"""

import os
from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    # --- Application ---
    APP_NAME: str = "AI Regulatory Compliance Assistant"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    # --- Embedding Model ---
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # --- ChromaDB ---
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    CHROMA_COLLECTION_NAME: str = "compliance_rules"

    # --- LLM Provider: "groq", "ollama", or "bedrock" ---
    LLM_PROVIDER: Literal["groq", "ollama", "bedrock"] = "groq"

    # --- Groq API Settings ---
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"

    # --- Ollama Settings ---
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"

    # --- AWS Bedrock Settings ---
    AWS_REGION: str = "us-east-1"
    BEDROCK_MODEL_ID: str = "anthropic.claude-3-sonnet-20240229-v1:0"

    # --- Chunking ---
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150

    # --- Agent ---
    MAX_RETRIEVAL_RESULTS: int = 5
    LLM_MAX_RETRIES: int = 3
    LLM_TEMPERATURE: float = 0.1

    # --- File Upload ---
    MAX_UPLOAD_SIZE_MB: int = 50
    UPLOAD_DIR: str = "./data/uploads"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton instance
settings = Settings()
