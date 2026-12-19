"""
Conservative Deterministic Intent-Aware RAG Router for DocuVortex Business Bot.

Design invariant:
- Never guess or risk skipping grounded brochure retrieval on ambiguous queries.
- Only skip RAG (`skip_rag=True`) for:
  1. `GREETING`: Pure greetings / pleasantries / closings with zero product or info requests.
  2. `MEMORY_RECALL`: Pure conversation history recall questions (referencing earlier messages/emails/names)
     containing zero product/pricing/specification/policy keywords.
  3. `LEAD_SUBMISSION`: Pure contact sharing / consultation booking / callback requests
     containing zero product/pricing/specification/warranty/policy questions.
- Every uncertain query or question involving products, pricing, specifications, comparisons,
  services, warranties, dealers, policies, or company offerings routes to `BROCHURE_RAG`.
"""

import re
from dataclasses import dataclass

# Pure conversational greetings/closings (single or multi-phrase like "Hello! Good morning!")
PURE_GREETING_REGEX = re.compile(
    r"^\s*(?:(?:hi+|hello+|hey+|hii+|greetings|good\s+(?:morning|afternoon|evening)|"
    r"thanks?(?:\s+you)?(?:\s+(?:so|very)\s+much)?|thank\s+you(?:\s+(?:so|very)\s+much)?|"
    r"ok(?:ay)?(?:\s+thanks?)?|got\s+it(?:\s+thanks?)?|great(?:\s+thanks?)?|"
    r"bye|goodbye|see\s+you|take\s+care|have\s+a\s+(?:good|nice|great)\s+day)[!.,\?\s]*)+\s*$",
    re.IGNORECASE,
)

# Any signal that the user might want brochure/website/factual knowledge -> MUST use RAG
DOMAIN_OR_FACT_SIGNAL_REGEX = re.compile(
    r"\b("
    r"price|pricing|cost|costs|rate|rates|fee|fees|emi|finance|financing|budget|cheap|expensive|discount|offer|offers|"
    r"spec|specs|specification|specifications|feature|features|benefit|benefits|engine|torque|power|bhp|ps|nm|"
    r"transmission|manual|automatic|petrol|diesel|ev|cng|hybrid|mileage|range|fuel|tank|battery|charging|"
    r"dimension|dimensions|wheel|wheels|tyre|tyres|tire|tires|brake|brakes|suspension|ground\s+clearance|"
    r"airbag|airbags|safety|abs|esp|adas|sunroof|infotainment|jbl|carplay|connectivity|"
    r"model|models|variant|variants|trim|trims|product|products|catalog|catalogue|brochure|brochures|manual|"
    r"service|services|maintenance|repair|roadside|assistance|toll|warranty|guarantee|refund|return|policy|policies|"
    r"dealer|dealers|showroom|test\s*drive|compare|comparison|difference|vs|versus|better|best|"
    r"safari|harrier|nexon|tiago|altroz|sierra|aura|hyundai|tata|hours|timing|timings|location|address"
    r")\b",
    re.IGNORECASE,
)

# Explicit memory recall patterns referencing prior conversation turns
MEMORY_RECALL_REGEX = re.compile(
    r"\b("
    r"(?:what|which)\s+(?:was\s+)?(?:the\s+)?(?:email|e-mail|phone|number|name|contact|detail|details)\s+(?:i|we)\s+(?:gave|shared|sent|provided|mentioned)|"
    r"what\s+did\s+i\s+(?:just\s+)?(?:say|ask|send|share|give)|"
    r"what\s+did\s+(?:you|we)\s+(?:just\s+)?(?:say|discuss|talk\s+about)|"
    r"remind\s+me\s+what\s+(?:i|you|we)|"
    r"earlier\s+(?:message|turn|email|phone|detail|question)"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BotIntentDecision:
    intent: str
    skip_rag: bool
    reason: str


def classify_bot_query_intent(
    query: str,
    has_history: bool = False,
    lead_detected: bool = False,
) -> BotIntentDecision:
    """
    Classifies customer query conservatively into one of:
    - GREETING (skip_rag=True)
    - MEMORY_RECALL (skip_rag=True)
    - LEAD_SUBMISSION (skip_rag=True)
    - BROCHURE_RAG (skip_rag=False)
    """
    q = (query or "").strip()
    if not q:
        return BotIntentDecision("GREETING", True, "empty_query")

    # Conservative safety check: if any product, price, spec, policy, service, or comparison signal exists -> RAG!
    has_domain_signal = bool(DOMAIN_OR_FACT_SIGNAL_REGEX.search(q))

    # 1. Pure greeting / acknowledgement / closing
    if PURE_GREETING_REGEX.match(q) and not has_domain_signal:
        return BotIntentDecision("GREETING", True, "pure_greeting_or_ack")

    # 2. Pure conversation-history recall (e.g. "What was the email I gave you earlier and what are the next steps?")
    if MEMORY_RECALL_REGEX.search(q) and not has_domain_signal:
        return BotIntentDecision("MEMORY_RECALL", True, "pure_memory_recall")

    # 3. Pure lead/appointment submission (e.g. "I am interested in scheduling a consultation. My email is ...")
    if lead_detected and not has_domain_signal:
        return BotIntentDecision("LEAD_SUBMISSION", True, "pure_lead_or_booking_no_fact_query")

    # 4. Default conservative path: grounded brochure retrieval
    return BotIntentDecision("BROCHURE_RAG", False, "domain_or_general_knowledge_query")
