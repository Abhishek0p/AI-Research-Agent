"""
Pydantic schemas for structured output generation.

These models define the structured format for research plans,
individual findings, and the final synthesized research report.
Using Pydantic ensures type-safe, validated output from the LLM.
"""

from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel, Field


class ResearchSubTask(BaseModel):
    """A single decomposed research sub-task."""

    id: int = Field(description="Sequential ID of the sub-task")
    query: str = Field(description="The specific research question to investigate")
    reasoning: str = Field(description="Why this sub-task is important for the overall query")
    priority: str = Field(
        default="medium",
        description="Priority level: high, medium, or low",
    )


class ResearchPlan(BaseModel):
    """The decomposed research plan with ordered sub-tasks."""

    original_query: str = Field(description="The user's original research query")
    sub_tasks: list[ResearchSubTask] = Field(
        description="List of 3-5 research sub-tasks ordered by priority"
    )
    estimated_complexity: str = Field(
        description="Overall complexity: simple, moderate, or complex"
    )


class SourceCitation(BaseModel):
    """A citation for a piece of information."""

    title: str = Field(description="Title of the source")
    url: str = Field(default="", description="URL of the source if available")
    snippet: str = Field(default="", description="Relevant excerpt from the source")


class ResearchFinding(BaseModel):
    """A single research finding with source attribution."""

    subtask_id: int = Field(description="ID of the sub-task this finding relates to")
    content: str = Field(description="The factual finding or insight")
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description="Sources supporting this finding",
    )
    confidence: str = Field(
        default="medium",
        description="Confidence level: high, medium, or low",
    )


class ReportSection(BaseModel):
    """A section within the research report."""

    heading: str = Field(description="Section heading")
    content: str = Field(description="Section content in markdown format")


class ResearchReport(BaseModel):
    """
    The final structured research report.

    This is the primary output of the research agent, containing
    a comprehensive analysis synthesized from all gathered findings.
    """

    title: str = Field(description="Professional title for the research report")
    executive_summary: str = Field(
        description="2-3 paragraph overview of key findings (150-250 words)"
    )
    key_findings: list[str] = Field(
        description="List of 5-8 main bullet-point discoveries"
    )
    detailed_sections: list[ReportSection] = Field(
        description="Detailed analysis organized into logical sections"
    )
    conclusion: str = Field(
        description="Concise summary of findings and their implications"
    )
    sources: list[str] = Field(
        description="List of all sources referenced in the report"
    )
    metadata: ReportMetadata = Field(
        default_factory=lambda: ReportMetadata(),
        description="Report generation metadata",
    )


class ReportMetadata(BaseModel):
    """Metadata about the report generation process."""

    generated_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Timestamp of report generation",
    )
    model_used: str = Field(default="gemini-2.0-flash", description="LLM model used")
    total_iterations: int = Field(default=0, description="Number of research iterations")
    tools_used: list[str] = Field(
        default_factory=list,
        description="List of tools used during research",
    )
    confidence_score: float = Field(
        default=0.0,
        description="Overall confidence score (0.0-1.0)",
    )
