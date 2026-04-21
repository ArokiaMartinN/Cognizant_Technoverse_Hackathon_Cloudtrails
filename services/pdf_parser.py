"""
PDF Parser Service.
Handles text extraction and intelligent section-based chunking.
"""

import re
import io
from typing import List, Tuple
import PyPDF2
from models.schemas import DocumentSection
from utils.config import settings


class PDFParserService:
    """Extracts and intelligently chunks PDF documents."""

    # Common CTD / regulatory section heading patterns
    HEADING_PATTERNS = [
        r"^(?:SECTION|CHAPTER|PART|MODULE)\s+\d+",             # SECTION 1, MODULE 2
        r"^\d+\.\d*\s+[A-Z]",                                   # 1.0 Introduction, 2.3 Summary
        r"^[IVXLC]+\.\s+",                                       # I. , II. , III.
        r"^(?:ANNEX|APPENDIX|ATTACHMENT)\s+[A-Z0-9]",           # ANNEX A, APPENDIX 1
        r"^[A-Z][A-Z\s]{5,}$",                                   # ALL CAPS HEADINGS (6+ chars)
    ]

    @staticmethod
    def extract_text(file_bytes: bytes) -> str:
        """Extract raw text from a PDF file."""
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)
        return "\n".join(pages_text)

    @staticmethod
    def extract_text_with_pages(file_bytes: bytes) -> List[Tuple[int, str]]:
        """Extract text with page number tracking."""
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        results = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                results.append((i + 1, text))
        return results

    @classmethod
    def detect_sections(cls, text: str) -> List[DocumentSection]:
        """
        Detect document sections based on heading patterns.
        Falls back to fixed-size chunking if no headings are found.
        """
        lines = text.split("\n")
        sections: List[DocumentSection] = []
        current_title = "Untitled Section"
        current_content_lines: List[str] = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                current_content_lines.append(line)
                continue

            # Check if this line matches a heading pattern
            is_heading = any(
                re.match(pattern, stripped, re.IGNORECASE)
                for pattern in cls.HEADING_PATTERNS
            )

            if is_heading:
                # Save previous section if it has content
                content = "\n".join(current_content_lines).strip()
                if content:
                    sections.append(DocumentSection(
                        title=current_title,
                        content=content
                    ))
                current_title = stripped
                current_content_lines = []
            else:
                current_content_lines.append(line)

        # Don't forget the last section
        content = "\n".join(current_content_lines).strip()
        if content:
            sections.append(DocumentSection(
                title=current_title,
                content=content
            ))

        # Fallback: if no sections detected, do semantic chunking
        if len(sections) <= 1:
            sections = cls._fallback_chunk(text)

        return sections

    @classmethod
    def _fallback_chunk(cls, text: str) -> List[DocumentSection]:
        """
        Fallback chunking: split by size with overlap.
        Uses sentence boundaries to avoid cutting mid-sentence.
        """
        chunk_size = settings.CHUNK_SIZE
        overlap = settings.CHUNK_OVERLAP
        sentences = re.split(r'(?<=[.!?])\s+', text)

        sections: List[DocumentSection] = []
        current_chunk = ""
        chunk_index = 1

        for sentence in sentences:
            if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                sections.append(DocumentSection(
                    title=f"Section {chunk_index}",
                    content=current_chunk.strip()
                ))
                # Keep overlap
                overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                current_chunk = overlap_text + " " + sentence
                chunk_index += 1
            else:
                current_chunk += " " + sentence

        # Last chunk
        if current_chunk.strip():
            sections.append(DocumentSection(
                title=f"Section {chunk_index}",
                content=current_chunk.strip()
            ))

        return sections

    @classmethod
    def chunk_text(cls, text: str) -> List[str]:
        """Simple chunking for embedding storage (used by /upload-compliance)."""
        sections = cls.detect_sections(text)
        chunks = []
        for section in sections:
            # If a section is too large, sub-chunk it
            if len(section.content) > settings.CHUNK_SIZE * 2:
                sub_sections = cls._fallback_chunk(section.content)
                for sub in sub_sections:
                    chunks.append(f"[{section.title}] {sub.content}")
            else:
                chunks.append(f"[{section.title}] {section.content}")
        return chunks
