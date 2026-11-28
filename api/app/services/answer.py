"""Turns a question into an AskResponse. This is where the query pipeline lives."""

from __future__ import annotations

import logging
import time
import uuid

from ..config import Settings
from ..logjson import request_id_var
from ..providers.llm.base import LLMProvider
from ..retrieval.base import Retriever
from ..routes import metrics as prom_metrics
from ..schemas import AskResponse, Citation, Passage, RetrievedRef
from .cache import SemanticCache
from .guardrails import GuardrailAction, check_query_guardrail, check_retrieval_guardrails
from .tracing import build_generation_prompt, emit_trace, prompt_hash

log = logging.getLogger("rahbar.answer")

# Module-level cache singleton
_cache_instance: SemanticCache | None = None


def get_cache(settings: Settings) -> SemanticCache:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SemanticCache(settings)
    return _cache_instance


def _validate_citations(citations: list[Citation], passages: list[Passage]) -> list[Citation]:
    """Every citation must match a chunk actually retrieved for that request. Unmatched citations are dropped."""
    valid: list[Citation] = []
    for cite in citations:
        c_src = cite.source.lower().strip()
        c_sec = cite.section.lower().strip()
        for p in passages:
            p_src = p.source.lower().strip()
            p_sec = p.section.lower().strip()
            if (not c_src or c_src in p_src or p_src in c_src) and (not c_sec or c_sec in p_sec or p_sec in c_sec):
                valid.append(cite)
                break
    return valid


def answer_question(
    question: str,
    retriever: Retriever,
    provider: LLMProvider,
    settings: Settings,
    is_followup: bool = False,
) -> AskResponse:
    t_start = time.perf_counter()
    rid = request_id_var.get() or uuid.uuid4().hex
    trace_id = rid
    cache = get_cache(settings)
    stage_ms: dict[str, float] = {}
    guardrail_actions: list[GuardrailAction] = []

    # 0. Input Guardrail
    t0 = time.perf_counter()
    in_guard = check_query_guardrail(question)
    guardrail_actions.append(in_guard)
    if in_guard.detected:
        prom_metrics.INJECTIONS_FLAGGED.labels(stage="input").inc()
    stage_ms["input_guardrail"] = round((time.perf_counter() - t0) * 1000, 2)

    # 1. Semantic Cache check (skip for follow-up questions)
    t_cache = time.perf_counter()
    cached_answer = None
    if retriever.name == "chroma" and hasattr(retriever, "embed_query"):
        query_vec = getattr(retriever, "embed_query")(question)
        cached_answer = cache.get(question, query_vec, is_followup=is_followup)
    stage_ms["cache_check"] = round((time.perf_counter() - t_cache) * 1000, 2)

    if cached_answer:
        prom_metrics.CACHE_EVENTS.labels(outcome="hit").inc()
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        stage_ms["total"] = total_ms
        emit_trace(
            {
                "trace_id": trace_id,
                "user_query": question,
                "rewritten_query": None,
                "embedding_model": settings.embed_model,
                "embedding_version": settings.embed_version,
                "collection": settings.collection,
                "retrieved_chunks": [],
                "filters_applied": {"superseded": {"$ne": True}},
                "reranked_order": None,
                "prompt": None,
                "prompt_hash": None,
                "llm_model": settings.llm_model,
                "llm_parameters": {"provider": f"{provider.name}-cache", "temperature": settings.temperature, "top_k": settings.top_k},
                "response": {
                    "answer": cached_answer.answer,
                    "answered_from_context": cached_answer.answered_from_context,
                    "confidence": cached_answer.confidence,
                },
                "citations": [c.model_dump() for c in cached_answer.citations],
                "guardrail_actions": [g.to_dict() for g in guardrail_actions],
                "latency_ms": stage_ms,
                "cache_status": "hit",
            },
            settings.traces_file,
        )
        log.info("serving answer from semantic cache", extra={"request_id": rid})
        return AskResponse(
            request_id=rid,
            answer=cached_answer.answer,
            citations=cached_answer.citations,
            answered_from_context=cached_answer.answered_from_context,
            confidence=cached_answer.confidence,
            retrieved=[],
            provider=f"{provider.name}-cache",
        )

    prom_metrics.CACHE_EVENTS.labels(outcome="miss").inc()

    # 2. Retrieve top-k chunks from Chroma (excludes superseded documents by default)
    t_ret = time.perf_counter()
    passages = retriever.retrieve(question, k=settings.top_k)
    ret_sec = time.perf_counter() - t_ret
    stage_ms["retrieve"] = round(ret_sec * 1000, 2)
    prom_metrics.STAGE_LATENCY.labels(stage="retrieve").observe(ret_sec)

    # 2b. Retrieval Guardrail (sanitize & log injected instructions in retrieved docs)
    t_rg = time.perf_counter()
    passages, ret_guards = check_retrieval_guardrails(passages)
    guardrail_actions.extend(ret_guards)
    for rg in ret_guards:
        if rg.detected:
            prom_metrics.INJECTIONS_FLAGGED.labels(stage="retrieval").inc()
    stage_ms["retrieval_guardrail"] = round((time.perf_counter() - t_rg) * 1000, 2)

    max_score = max([p.score for p in passages], default=0.0)
    if passages:
        prom_metrics.TOP1_SIMILARITY.observe(max_score)

    filters_applied = {"superseded": {"$ne": True}} if retriever.name == "chroma" else {}
    retrieved_trace = [
        {
            "chunk_id": p.chunk_id,
            "document_id": p.document_id or p.source,
            "document_version": p.document_version or "unknown",
            "source": p.source,
            "section": p.section,
            "page": p.page,
            "score": p.score,
            "text": p.text,
        }
        for p in passages
    ]
    exact_prompt = build_generation_prompt(question, passages)
    p_hash = prompt_hash(exact_prompt)

    # 3. Check relevance floor: if highest score does not clear relevance floor, abstain honestly
    if passages and max_score < settings.relevance_floor:
        prom_metrics.ABSTENTIONS.inc()
        guardrail_actions.append(
            GuardrailAction(
                stage="relevance_floor",
                detected=True,
                action="abstain",
                reason=f"Top-1 score {max_score:.4f} < relevance_floor {settings.relevance_floor}.",
            )
        )
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        stage_ms["total"] = total_ms
        abstain_text = "I cannot find sufficient evidence in the verified university documents to answer your question."

        emit_trace(
            {
                "trace_id": trace_id,
                "user_query": question,
                "rewritten_query": None,
                "embedding_model": settings.embed_model,
                "embedding_version": settings.embed_version,
                "collection": settings.collection,
                "retrieved_chunks": retrieved_trace,
                "filters_applied": filters_applied,
                "reranked_order": [p.chunk_id for p in passages],
                "prompt": exact_prompt,
                "prompt_hash": p_hash,
                "llm_model": settings.llm_model,
                "llm_parameters": {"provider": provider.name, "temperature": settings.temperature, "top_k": settings.top_k},
                "response": {
                    "answer": abstain_text,
                    "answered_from_context": False,
                    "confidence": "low",
                },
                "citations": [],
                "guardrail_actions": [g.to_dict() for g in guardrail_actions],
                "latency_ms": stage_ms,
                "cache_status": "miss",
            },
            settings.traces_file,
        )
        log.info(
            "retrieval below relevance floor, abstaining honestly",
            extra={"max_score": max_score, "floor": settings.relevance_floor},
        )
        return AskResponse(
            request_id=rid,
            answer=abstain_text,
            citations=[],
            answered_from_context=False,
            confidence="low",
            retrieved=[
                RetrievedRef(
                    chunk_id=p.chunk_id, source=p.source, section=p.section, page=p.page, score=p.score, text=p.text[:500]
                )
                for p in passages
            ],
            provider=provider.name,
        )

    # 4. Generate schema-constrained answer
    t_gen = time.perf_counter()
    answer = provider.generate(question, passages)
    gen_sec = time.perf_counter() - t_gen
    stage_ms["generate"] = round(gen_sec * 1000, 2)
    prom_metrics.STAGE_LATENCY.labels(stage="generate").observe(gen_sec)

    # 5. Citation grounding validation: ensure citations match actual retrieved chunks
    t_val = time.perf_counter()
    grounded_citations = _validate_citations(answer.citations, passages)
    if len(grounded_citations) < len(answer.citations):
        guardrail_actions.append(
            GuardrailAction(
                stage="citation_grounding",
                detected=True,
                action="dropped_unmatched_citations",
                reason=f"Dropped {len(answer.citations) - len(grounded_citations)} citation(s) not matching retrieved chunks.",
            )
        )
    stage_ms["validate_citations"] = round((time.perf_counter() - t_val) * 1000, 2)

    if not answer.answered_from_context:
        prom_metrics.ABSTENTIONS.inc()

    # 6. Store in cache if safe: never cache abstentions, errors, or follow-ups
    if answer.answered_from_context and retriever.name == "chroma" and hasattr(retriever, "embed_query"):
        query_vec = getattr(retriever, "embed_query")(question)
        cache.set(question, query_vec, answer)

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    stage_ms["total"] = total_ms

    emit_trace(
        {
            "trace_id": trace_id,
            "user_query": question,
            "rewritten_query": None,
            "embedding_model": settings.embed_model,
            "embedding_version": settings.embed_version,
            "collection": settings.collection,
            "retrieved_chunks": retrieved_trace,
            "filters_applied": filters_applied,
            "reranked_order": [p.chunk_id for p in passages],
            "prompt": exact_prompt,
            "prompt_hash": p_hash,
            "llm_model": settings.llm_model,
            "llm_parameters": {"provider": provider.name, "temperature": settings.temperature, "top_k": settings.top_k},
            "response": {
                "answer": answer.answer,
                "answered_from_context": answer.answered_from_context,
                "confidence": answer.confidence,
            },
            "citations": [c.model_dump() for c in grounded_citations],
            "guardrail_actions": [g.to_dict() for g in guardrail_actions],
            "latency_ms": stage_ms,
            "cache_status": "miss",
        },
        settings.traces_file,
    )

    log.info(
        "answered",
        extra={
            "retriever": retriever.name,
            "provider": provider.name,
            "top_k": settings.top_k,
            "chunk_ids": [p.chunk_id for p in passages],
            "scores": [round(p.score, 4) for p in passages],
            "answered_from_context": answer.answered_from_context,
            "citations_count": len(grounded_citations),
        },
    )

    return AskResponse(
        request_id=rid,
        answer=answer.answer,
        citations=grounded_citations,
        answered_from_context=answer.answered_from_context,
        confidence=answer.confidence,
        retrieved=[
            RetrievedRef(
                chunk_id=p.chunk_id, source=p.source, section=p.section, page=p.page, score=p.score, text=p.text[:500]
            )
            for p in passages
        ],
        provider=provider.name,
    )
