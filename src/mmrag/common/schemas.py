"""Pydantic schemas shared across the pipeline."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ElementType = Literal[
    "section_heading", "paragraph", "procedure_step", "warning",
    "table", "table_row", "figure", "caption",
]
Severity = Literal["WARNING", "CAUTION", "NOTE"]
EdgeType = Literal[
    "PART_OF", "NEXT_STEP", "HAS_WARNING", "REFERENCES", "CAPTION_OF", "SPECIFIES", "MENTIONS",
]
QuestionType = Literal["text", "table", "figure", "multihop", "warning", "unanswerable"]
ConfigName = Literal["A", "B", "C", "D"]


class BBox(BaseModel):
    """Bounding box in PDF points, origin at the top-left of the page."""

    x0: float
    y0: float
    x1: float
    y1: float


class Element(BaseModel):
    id: str
    doc_id: str
    page: int = Field(description="1-based page number in the source PDF")
    bbox: BBox | None = None
    type: ElementType
    section_path: list[str] = Field(default_factory=list)
    text: str = ""
    order: int = Field(description="reading-order index within the document")
    # warnings
    severity: Severity | None = None
    # procedures
    procedure_id: str | None = None
    step_number: int | None = None
    # tables
    table_id: str | None = None
    table_label: str | None = None
    row_index: int | None = None
    headers: list[str] | None = None
    # figures
    figure_label: str | None = None  # e.g. "Figure 13-45"
    image_path: str | None = None  # PNG crop, relative to parsed_dir (configs/parsing.yaml)
    caption_id: str | None = None
    description: str | None = None  # dense VLM description of a figure
    meta: dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    src: str
    dst: str
    type: EdgeType
    method: Literal["rule", "llm"] = "rule"
    meta: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    element_id: str
    doc_id: str
    page: int
    section_path: list[str] = Field(default_factory=list)
    label: str | None = None  # figure/table label if any


class TraceStep(BaseModel):
    node: str
    detail: dict[str, Any] = Field(default_factory=dict)
    duration_s: float = 0.0


class AnswerResult(BaseModel):
    question: str
    config: ConfigName
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    figure_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    context_ids: list[str] = Field(default_factory=list, description="ranked context given to the generator")
    trace: list[TraceStep] = Field(default_factory=list)
    verifier: dict[str, Any] | None = None
    latency_s: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class EvidenceQuote(BaseModel):
    doc_id: str
    page: int
    quote: str


class QARecord(BaseModel):
    id: str
    question: str
    gold_answer: str
    type: QuestionType
    split: Literal["dev", "test"] | None = None
    evidence_quotes: list[EvidenceQuote] = Field(default_factory=list)
    gold_evidence_ids: list[str] = Field(default_factory=list)
    gold_evidence_groups: list[list[str]] = Field(
        default_factory=list, description="one group per evidence quote, figure or required warning; "
        "a group is found when any of its ids is retrieved")
    gold_pages: list[str] = Field(default_factory=list, description='"<doc_id>:<page>"')
    gold_figure_ids: list[str] = Field(default_factory=list)
    gold_numeric_values: list[str] = Field(default_factory=list)
    required_warning_ids: list[str] = Field(default_factory=list)
    notes: str = ""
