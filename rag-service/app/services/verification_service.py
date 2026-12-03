from langsmith import traceable
import logging

from app.core.config import settings
from app.services.llm_provider import chat
from app.utils.json_utils import extract_json


logger = logging.getLogger(__name__)


# ==========================================================
# Verify Generated Answer
# ==========================================================

@traceable(name="verify_answer", run_type="chain")
def verify_answer(
    question: str,
    answer: str,
    context: str
):
    """Verify evidence support and coverage of the question's explicit parts."""

    prompt = f"""
You are an expert RAG verification system.

Your job is to separately verify whether the generated answer is supported by the retrieved
context and whether it completely answers the question.

Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}

Instructions:

- Compare ONLY with the retrieved context.
- Do NOT use outside knowledge.
- Conclusions that follow directly from the context count as supported, e.g. a path
  traced through connections the context lists, or a result the context shows.
- Set supported=true only when every stated factual claim is supported by the context.
  A truthful statement that a detail was not found may be supported.
- Set complete=true only when every explicit part of the question is answered at the
  specificity requested. A descriptive phrase is not a substitute for a requested name,
  locality, date, quantity or other specific value.
- Before deciding complete, enumerate every distinct answer component the question requires
  in "required_parts". For each component, set "addressed" only if the answer actually
  responds to it, and provide an exact short "answer_excerpt" copied from the answer.
- "supported" checks the claims that the answer makes against context. "complete" checks
  whether it addresses every required component; an answer can be supported but incomplete.
- If an answer omits a requested part, gives only a related description, or says it was
  not found in this retrieval context, set complete=false and list the missing part in
  missing_parts. This lets adaptive retrieval search for more evidence; it does not make
  an otherwise truthful answer unsupported.
- Judge only what is needed to answer the question; do not require unrelated details merely
  because they appear in the context.
- A part the answer marks "Not found in the retrieved text" is an honest gap, not an
  unsupported claim. An answer that says information is missing or was never given is
  supported when the context indeed lacks it.
- Check that the answer is about the same thing the question asks about. If the question
  names a device, case, section, person or document and the answer states facts that the
  context attaches to a DIFFERENT one, set "entity_mismatch" to true and supported to false.
- An answer that only acknowledges or restates what the user said in the Question ("Noted:
  your deadline is 15 November") is supported by the Question itself.
- Sections of the context headed CONVERSATION STATE, HAND-OFF or VERIFIED MEMORY hold what
  was said earlier in this conversation; an answer about the conversation may rely on them.
- List each unsupported statement in "unsupported_claims" (at most 5, each under 25
  words; empty when all stated claims are supported).
- List each omitted answer component in "missing_parts" (at most 5, each under 25 words;
  empty when complete).
- "required_parts" must be a non-empty array of objects with "part", boolean "addressed",
  and "answer_excerpt" (an exact answer substring when addressed, otherwise an empty string).
- Return complete=true only when every required_parts entry is addressed and its excerpt
  appears verbatim in the answer. Return complete=false when required_parts is absent,
  empty, malformed, or contains an unaddressed component.
- Return ONLY valid JSON.

Example:

{{
    "supported": true,
    "complete": true,
    "confidence": 0.94,
    "reason": "The answer is fully supported by the retrieved context.",
    "entity_mismatch": false,
    "unsupported_claims": [],
    "missing_parts": [],
    "required_parts": [
        {{"part": "requested answer component", "addressed": true, "answer_excerpt": "exact answer words"}}
    ]
}}
"""

    response = chat(

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0,

        # Optionally a different model/provider than the generator's, so
        # generation and verification are independent. Empty = unchanged.
        model=settings.VERIFIER_MODEL or None,
        provider=settings.VERIFIER_PROVIDER or None,

    )

    content = response["message"]["content"].strip()

    result = extract_json(content)

    if not isinstance(result, dict):

        logger.warning("Verification parsing failed")

        return {

            "supported": False,

            "confidence": 0.0,

            "reason": "Verification parsing failed."

        }

    raw_missing_parts = result.get("missing_parts")
    missing_parts = (
        [part.strip() for part in raw_missing_parts if isinstance(part, str) and part.strip()]
        if isinstance(raw_missing_parts, list) else []
    )
    raw_required_parts = result.get("required_parts")
    required_parts = []
    derived_missing = []
    required_parts_valid = isinstance(raw_required_parts, list) and bool(raw_required_parts)
    normalized_answer = " ".join(answer.split()).casefold()

    if isinstance(raw_required_parts, list):
        for item in raw_required_parts:
            if not isinstance(item, dict):
                required_parts_valid = False
                continue
            part = item.get("part")
            addressed = item.get("addressed")
            excerpt = item.get("answer_excerpt")
            if not isinstance(part, str) or not part.strip() or not isinstance(addressed, bool):
                required_parts_valid = False
                continue
            part = " ".join(part.split())
            excerpt = " ".join(excerpt.split()) if isinstance(excerpt, str) else ""
            excerpt_matches = bool(excerpt) and excerpt.casefold() in normalized_answer
            addressed = addressed and excerpt_matches
            required_parts.append({
                "part": part,
                "addressed": addressed,
                "answer_excerpt": excerpt if addressed else "",
            })
            if not addressed:
                derived_missing.append(part)

    missing_parts = list(dict.fromkeys([*missing_parts, *derived_missing]))
    result["required_parts"] = required_parts
    result["complete"] = (
        result.get("complete") is True
        and required_parts_valid
        and len(required_parts) == len(raw_required_parts)
        and all(part["addressed"] for part in required_parts)
        and not missing_parts
    )
    if not result["complete"] and not missing_parts:
        missing_parts = ["The verifier could not confirm every required answer component."]
    result["missing_parts"] = missing_parts
    unsupported_claims = result.get("unsupported_claims")
    result["unsupported_claims"] = (
        [claim for claim in unsupported_claims if isinstance(claim, str)]
        if isinstance(unsupported_claims, list) else []
    )

    # A right answer about the wrong thing is not a supported answer.
    if result.get("entity_mismatch") is True:
        result["supported"] = False

    return result
