"""
Pydantic models for request/response schemas.
Defines the strict contract for API inputs and outputs.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime


# ──────────────────────────────────────────────
# Response Models
# ──────────────────────────────────────────────

class ComplianceIssue(BaseModel):
    """A single compliance issue found during validation."""
    type: Literal["missing", "incorrect", "inconsistent"] = Field(
        ..., description="Category of the compliance issue"
    )
    description: str = Field(
        ..., description="Detailed description of what is wrong"
    )
    severity: Literal["low", "medium", "high"] = Field(
        ..., description="Severity level of the issue"
    )


class SectionResult(BaseModel):
    """Validation result for a single document section."""
    section: str = Field(
        ..., description="Name or identifier of the section"
    )
    section_summary: str = Field(
        default="", description="Brief summary of the section content"
    )
    is_compliant: bool = Field(
        default=True, description="Whether this section passes compliance"
    )
    issues: List[ComplianceIssue] = Field(
        default_factory=list, description="List of issues found"
    )
    suggestions: List[str] = Field(
        default_factory=list, description="Improvement suggestions"
    )
    compliance_score: int = Field(
        default=100, ge=0, le=100, description="Section compliance score (0-100)"
    )


class ComplianceReport(BaseModel):
    """Full compliance report returned by /check-submission."""
    filename: str
    total_sections: int
    compliance_score: float = Field(
        ..., ge=0, le=100, description="Overall compliance score"
    )
    sections: List[SectionResult]
    summary: str = Field(
        default="", description="Executive summary of the compliance check"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )


class UploadResponse(BaseModel):
    """Response for /upload-compliance endpoint."""
    status: str
    message: str
    filename: str
    total_chunks: int
    sections_detected: List[str]


# ──────────────────────────────────────────────
# Internal Models (used by the agent)
# ──────────────────────────────────────────────

class DocumentSection(BaseModel):
    """A parsed section of a document."""
    title: str
    content: str
    page_numbers: List[int] = Field(default_factory=list)


class RetrievedRule(BaseModel):
    """A compliance rule retrieved from the vector DB."""
    text: str
    source: str
    similarity_score: float
    metadata: dict = Field(default_factory=dict)
