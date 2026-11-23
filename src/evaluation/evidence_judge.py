from __future__ import annotations
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

class EvidenceJudgment(BaseModel):
    evidence_idx: int = Field(description="Index of the gold evidence, 0-based")
    covered: bool = Field(description="True if at least one retrieved chunk supports this evidence")
    supporting_ranks: list[int] = Field(
        default_factory=list,
        description="1-based ranks of retrieved chunks that support this evidence",
    )
    rationale: str = Field(description="Short justification")

    @field_validator("supporting_ranks")
    @classmethod
    def ranks_positive(cls, v: list[int]) -> list[int]:
        return [int(r) for r in v if int(r) >= 1]

class EvidenceJudgments(BaseModel):
    judgments: list[EvidenceJudgment]

SYSTEM = """You are an IR relevance judge for financial filings.
For EACH gold evidence, decide if the retrieved chunks cover it.
Paraphrase/table equivalence is enough; exact string match is not required.
supporting_ranks are 1-based. covered must be true iff supporting_ranks is non-empty.
Return one judgment per evidence, in order (evidence_idx = 0..N-1)."""


def _truncate(text: str, max_chars: int) -> str:
    text = text.strip()
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def build_judge_prompt(
    question: str,
    evidences: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
    *,
    max_evidence_chars: int = 1200,
    max_chunk_chars: int = 800,
) -> str:
    ev_lines = []
    for i, ev in enumerate(evidences):
        body = _truncate(str(ev.get("evidence_text", "")), max_evidence_chars)
        page = ev.get("evidence_page_num", "?")
        ev_lines.append(f"[E{i}] (page {page})\n{body}")

    chunk_lines = []
    for item in retrieved:
        rank = item["rank"]
        body = _truncate(item["page_content"], max_chunk_chars)
        meta = item.get("metadata") or {}
        page = meta.get("page", meta.get("page_number", "?"))
        chunk_lines.append(f"[R{rank}] (page {page})\n{body}")

    return (
        f"QUESTION:\n{question}\n\n"
        f"GOLD EVIDENCE ({len(evidences)}):\n"
        + "\n\n".join(ev_lines)
        + f"\n\nRETRIEVED CHUNKS top-{len(retrieved)}:\n"
        + "\n\n".join(chunk_lines)
    )


def judge_evidence_coverage(
    llm: BaseChatModel,
    *,
    question: str,
    evidences: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
) -> dict[str, Any]:
    structured_llm = llm.with_structured_output(EvidenceJudgments)
    # If a provider fails json_schema, try:
    # structured_llm = llm.with_structured_output(EvidenceJudgments, method="function_calling")

    prompt = build_judge_prompt(question, evidences, retrieved)
    try:
        result: EvidenceJudgments = structured_llm.invoke(
            [SystemMessage(content=SYSTEM), HumanMessage(content=prompt)]
        )
        judgments = []
        for j in result.judgments:
            ranks = j.supporting_ranks
            judgments.append(
                {
                    "evidence_idx": j.evidence_idx,
                    "covered": bool(ranks) if ranks else bool(j.covered),
                    "supporting_ranks": ranks,
                    "rationale": j.rationale,
                }
            )
        return {"judgments": judgments, "raw_response": result.model_dump(), "error": None}
    except Exception as e:
        return {"judgments": None, "raw_response": None, "error": str(e)}