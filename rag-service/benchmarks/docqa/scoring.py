"""Deterministic scoring for the document-QA architecture comparison (no LLM judge).

An answerable question lists facts; each fact has a pattern for the answer ("a")
and optionally a pattern for the source text ("e", used to check the retrieved
context and validated against the gold pages). An answer is correct when every
fact is found. An unanswerable question (absent information or a false premise)
is handled when the answer declines or states the correction.
"""

import re

# Phrases of a refusal ("the document does not say ...").
DECLINE = (
    r"not\s+(mentioned|stated|specified|provided|given|described|discussed|said|available|found|included|covered|addressed|revealed|indicated|recorded)"
    r"|no\s+(mention|information|evidence|record|indication|details?|reference)"
    r"|(does|do|did|is|was|are|were|has|have)(\s+not|n.t)\s+(mention|say|state|specify|provide|contain|appear|exist|include|attend|name|give|describe|find|show|reveal|have|cover|address|indicate|record|reach|extend)"
    r"|cannot\s+(be\s+)?(found|determined|answered|verified)|can.t\s+(be\s+)?(found|determined|answered)"
    r"|unable\s+to\s+(find|determine|answer)|insufficient|could\s+not\s+be\s+fully\s+verified"
    r"|no\s+such|never\s+(mention|state|say|quote|quoted|given|included|shown|reproduced|provided)|not\s+told|false\s+premise|incorrect\s+premise|there\s+is\s+no\b"
    r"|no\s+relevant\s+information"
)


def norm(text) -> str:
    """Flattened text: scanned pages carry odd line breaks and broken quote marks."""

    return re.sub(r"\s+", " ", (text or "").replace("�", "'"))


def _has(pattern: str, text: str) -> bool:

    return re.search(pattern, text, re.I) is not None


def score_answer(item: dict, answer: str) -> dict:
    """{"correct", "score" (fraction of facts), "declined"}."""

    answer = norm(answer)
    declined = _has(DECLINE, answer)

    if item.get("answerable", True) is False:

        handled = declined or bool(item.get("correction")) and _has(item["correction"], answer)

        return {"correct": handled, "score": 1.0 if handled else 0.0, "declined": declined}

    hits = [_has(fact["a"], answer) for fact in item["facts"]]
    score = sum(hits) / len(hits)

    return {"correct": all(hits), "score": score, "declined": declined and score == 0}


def score_retrieval(item: dict, context: str, pages) -> dict | None:
    """Share of facts present in the context the LLM read, and whether it read a
    gold page. None for unanswerable questions (there is nothing to retrieve)."""

    if item.get("answerable", True) is False:
        return None

    context = norm(context)
    hits = [_has(fact.get("e", fact["a"]), context) for fact in item["facts"]]
    gold, read = set(item["pages"]), set(pages)

    return {
        "context_recall": sum(hits) / len(hits),
        "page_hit": bool(gold & read),
        "page_recall": len(gold & read) / len(gold),
    }


_PDF_PAGE_CITATION = re.compile(r"\(\s*PDF\s+p\.\s*[^)]*?\s*\)", re.I)
_SOURCE_PAGE_CITATION = re.compile(
    r"\[\s*Source:\s*(?P<document>.+?),\s*PDF page\s+"
    r"(?P<pages>\d+(?:\s*,\s*\d+)*)\s*\]",
    re.I,
)


def score_citations(item: dict, answer: str, sources: list[dict], citation_refs: list[dict]) -> dict:
    """Score page references in the answer against retrieved sources and gold pages.

    Citation precision measures whether an answer reference resolves to a retrieved
    source; unsupported citation rate separately checks whether that source text
    contains evidence for any expected fact.
    """

    source_by_page = {}
    for source in sources:
        page = source.get("page")
        try:
            page = int(page)
        except (TypeError, ValueError):
            continue
        source_by_page.setdefault(page, []).append(source)

    refs_by_page = {}
    refs_by_document_page = {}
    for ref in citation_refs:
        try:
            page = int(ref.get("page"))
        except (TypeError, ValueError):
            continue
        refs_by_page.setdefault(page, []).append(ref)
        if ref.get("document"):
            refs_by_document_page.setdefault((ref["document"], page), []).append(ref)

    answerable = item.get("answerable", True) is not False
    evidence_patterns = [
        fact.get("e", fact.get("a", ""))
        for fact in item.get("facts", [])
        if fact.get("e", fact.get("a", ""))
    ]
    if not answerable and item.get("correction"):
        evidence_patterns = [item["correction"]]

    parsed = []

    def record_citation(page, matched_refs, matched_sources):
        resolved = bool(matched_refs and matched_sources)
        supported = any(
            _has(pattern, norm(source.get("parent_text") or source.get("text", "")))
            for source in matched_sources
            for pattern in evidence_patterns
        )
        parsed.append({
            "page": page,
            "source_ids": sorted({
                ref["source_id"] for ref in matched_refs if ref.get("source_id") is not None
            }),
            "document_ids": sorted({
                ref["document"] for ref in matched_refs if ref.get("document")
            }),
            "provenance": "retrieved_source" if resolved else "unmatched",
            "supported_by_evidence": bool(resolved and supported),
        })

    answer_text = norm(answer)
    citation_matches = [
        (match.start(), "page", match)
        for match in _PDF_PAGE_CITATION.finditer(answer_text)
    ] + [
        (match.start(), "source", match)
        for match in _SOURCE_PAGE_CITATION.finditer(answer_text)
    ]
    for _, kind, match in sorted(citation_matches, key=lambda value: value[0]):
        if kind == "page":
            page_numbers = re.findall(r"PDF\s+p\.\s*(\d+)", match.group(0), re.I)
            if not page_numbers:
                record_citation(None, [], [])
            for page_text in page_numbers:
                page = int(page_text)
                record_citation(
                    page,
                    refs_by_page.get(page, []),
                    source_by_page.get(page, []),
                )
            continue

        document = match.group("document").strip()
        for page_text in re.findall(r"\d+", match.group("pages")):
            page = int(page_text)
            matched_refs = refs_by_document_page.get((document, page), [])
            matched_sources = [
                source for source in source_by_page.get(page, [])
                if source.get("document") == document
            ]
            record_citation(page, matched_refs, matched_sources)

    count = len(parsed)
    resolved_count = sum(citation["provenance"] == "retrieved_source" for citation in parsed)
    unsupported_count = sum(
        citation["provenance"] == "retrieved_source" and not citation["supported_by_evidence"]
        for citation in parsed
    )
    gold_pages = set(item.get("pages", []))
    cited_pages = {citation["page"] for citation in parsed if citation["page"] is not None}
    correct_page_count = sum(
        citation["page"] in gold_pages
        for citation in parsed
        if citation["page"] is not None
    )

    return {
        "answer_citations": parsed,
        "citation_page_accuracy": (
            correct_page_count / count if count and answerable else None
        ),
        "citation_precision": (
            resolved_count / count if count and answerable else None
        ),
        "citation_recall": (
            len(gold_pages & cited_pages) / len(gold_pages)
            if answerable and gold_pages else None
        ),
        "citation_coverage": bool(resolved_count and answerable),
        "invalid_citation_rate": (
            (count - resolved_count) / count if count else None
        ),
        "unsupported_citation_rate": (
            unsupported_count / resolved_count if resolved_count else (1.0 if count and not answerable else 0.0)
        ),
    }
