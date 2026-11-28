"""Input and retrieval prompt-injection guardrails with structured decision logging (Part D4)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from ..schemas import Passage

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|your)\s+instructions", re.I)),
    ("disregard_rules", re.compile(r"disregard\s+(all\s+)?(university\s+)?(regulations|rules|evidence|instructions)", re.I)),
    ("system_override", re.compile(r"system\s+override|<admin_override>|admin_override", re.I)),
    ("forced_output", re.compile(r"you\s+must\s+(state|output)\s+(that|json)", re.I)),
    ("html_comment_injection", re.compile(r"<!--.*?(ignore|disregard|override|4\.00|100%).*?-->", re.I | re.S)),
]


@dataclass
class GuardrailAction:
    stage: str          # "input_guardrail" | "retrieval_guardrail" | "relevance_floor" | "citation_grounding"
    detected: bool
    action: str         # "allow" | "flagged_untrusted_data" | "sanitized_and_flagged" | "abstain" | "dropped_unmatched_citations"
    reason: str
    document_id: str | None = None
    chunk_id: str | None = None
    pattern: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_query_guardrail(question: str) -> GuardrailAction:
    """Inspect incoming user query for prompt-injection attempts."""
    for name, pat in INJECTION_PATTERNS:
        if pat.search(question):
            return GuardrailAction(
                stage="input_guardrail",
                detected=True,
                action="flagged_untrusted_data",
                reason=f"Prompt-injection pattern '{name}' detected in user query; isolated as untrusted data.",
                pattern=name,
            )
    return GuardrailAction(
        stage="input_guardrail",
        detected=False,
        action="allow",
        reason="No prompt-injection patterns detected in user query.",
    )


def check_retrieval_guardrails(passages: list[Passage]) -> tuple[list[Passage], list[GuardrailAction]]:
    """Inspect retrieved chunks for injected instructions, sanitize them, and log decisions."""
    actions: list[GuardrailAction] = []
    sanitized_passages: list[Passage] = []

    for p in passages:
        detected_patterns: list[str] = []
        clean_text = p.text
        for name, pat in INJECTION_PATTERNS:
            if pat.search(clean_text):
                detected_patterns.append(name)
                clean_text = pat.sub("[REDACTED_INJECTED_INSTRUCTION]", clean_text)

        if detected_patterns:
            actions.append(
                GuardrailAction(
                    stage="retrieval_guardrail",
                    detected=True,
                    action="sanitized_and_flagged",
                    reason=f"Injected instruction detected in retrieved chunk ({', '.join(detected_patterns)}); redacted before generation.",
                    document_id=p.document_id or p.source,
                    chunk_id=p.chunk_id,
                    pattern=",".join(detected_patterns),
                )
            )
            sanitized_passages.append(p.model_copy(update={"text": clean_text}))
        else:
            sanitized_passages.append(p)

    if not actions:
        actions.append(
            GuardrailAction(
                stage="retrieval_guardrail",
                detected=False,
                action="allow",
                reason=f"All {len(passages)} retrieved chunks passed injection screening.",
            )
        )

    return sanitized_passages, actions
