import asyncio
import json
import os
import re
import time
import uuid
import yaml
from typing import AsyncGenerator, Dict, Any, Optional, List
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

from business_assistant.cache import get_cached_bot, set_cached_bot
from business_assistant.intent import classify_bot_query_intent
from business_assistant.tools.rag_tool import get_brochure_rag_tool, warm_bot_rag
from src.chains.qa_chain import GEMINI_MODELS
from src.database.db import get_db_cursor
from src.logger import logging, log_latency
from src.utils.perf import log_perf_kv, mask_pii


EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,9}")
NAME_REGEX = re.compile(r"(?:my name is|i am|i'm|this is|call me|name:)\s+([A-Za-z\s]{2,30})", re.IGNORECASE)

# Dynamic booking & appointment intent across all industries (Clinics, Salons, Restaurants, Auto, B2B, etc.)
BOOKING_INTENT_REGEX = re.compile(
    r"\b("
    r"book\s+(?:an?\s+)?(?:appointment|session|slot|table|visit|test\s*drive|consultation|service|call|demo)|"
    r"schedule\s+(?:an?\s+)?(?:appointment|call|meeting|visit|consultation|test\s*drive|session|demo)|"
    r"reserve\s+(?:a\s+)?(?:table|seat|slot|room|ticket|vehicle)|"
    r"make\s+an?\s+appointment|"
    r"fix\s+an?\s+appointment|"
    r"set\s+up\s+an?\s+appointment|"
    r"need\s+an?\s+appointment|"
    r"appointment\s+booking"
    r")\b",
    re.IGNORECASE,
)

# Callback & direct contact request
CALLBACK_INTENT_REGEX = re.compile(
    r"\b("
    r"call\s+me(?:\s+back)?|"
    r"callback|"
    r"contact\s+me|"
    r"have\s+(?:someone|an?\s+agent|sales|your\s+team)\s+call\s+me|"
    r"reach\s+out(?:\s+to\s+me)?|"
    r"get\s+in\s+touch(?:\s+with\s+me)?"
    r")\b",
    re.IGNORECASE,
)

# Purchase & ordering intent
PURCHASE_INTENT_REGEX = re.compile(
    r"\b("
    r"want\s+to\s+(?:buy|purchase|order|reserve|hire|subscribe)|"
    r"ready\s+to\s+(?:buy|purchase|order|book)|"
    r"place\s+an?\s+order|"
    r"how\s+can\s+i\s+(?:buy|order|book|reserve)|"
    r"sign\s+me\s+up|"
    r"order\s+now"
    r")\b",
    re.IGNORECASE,
)

# Formal quote request
QUOTE_REQUEST_REGEX = re.compile(
    r"\b("
    r"(?:send|give|email|share)\s+(?:me\s+)?(?:a\s+)?(?:formal\s+)?(?:quotation|quote|estimate|pricing\s+proposal)|"
    r"request\s+(?:a\s+)?(?:quote|quotation|estimate)|"
    r"on-road\s+price\s+quote|"
    r"get\s+(?:a\s+)?quote"
    r")\b",
    re.IGNORECASE,
)

ADMIN_TEST_USERNAMES = {"admin", "admin1", "admin2", "admin3", "customer", "guest", "tester", "test", "anonymous", "user"}


def _detect_lead_intent(
    customer_username: str,
    user_message: str,
) -> Optional[dict]:
    """
    Pure CPU (<0.2ms) regex extraction of customer contact details (Name, Email, Phone)
    and high commercial intent (booking, callback, purchase, formal quote).
    Returns extracted signals dict if lead-worthy, or None otherwise.
    """
    email_match = EMAIL_REGEX.search(user_message)
    extracted_email = email_match.group(0).strip() if email_match else None

    extracted_phone = None
    phone_candidates = PHONE_REGEX.findall(user_message)
    for cand in phone_candidates:
        cand_digits = re.sub(r"\D", "", cand)
        if 7 <= len(cand_digits) <= 15:
            extracted_phone = cand.strip()
            break

    extracted_name = None
    name_match = NAME_REGEX.search(user_message)
    if name_match:
        cand_name = name_match.group(1).strip()
        cand_name = re.sub(r"\b(and|or|my|email|phone|here|is)\b.*$", "", cand_name, flags=re.IGNORECASE).strip()
        if 2 <= len(cand_name) <= 40:
            extracted_name = cand_name

    clean_username = (customer_username or "").strip()
    is_admin_or_test = clean_username.lower() in ADMIN_TEST_USERNAMES or clean_username.lower().startswith("admin")
    if not extracted_name and clean_username and not is_admin_or_test:
        extracted_name = clean_username

    is_booking = bool(BOOKING_INTENT_REGEX.search(user_message))
    is_callback = bool(CALLBACK_INTENT_REGEX.search(user_message))
    is_purchase = bool(PURCHASE_INTENT_REGEX.search(user_message))
    is_quote = bool(QUOTE_REQUEST_REGEX.search(user_message))

    has_contact = bool(extracted_email or extracted_phone)
    has_high_intent = is_booking or is_callback or is_purchase or is_quote

    if not (has_contact or has_high_intent):
        return None

    if is_booking:
        inquiry_type = "appointment"
    elif is_callback:
        inquiry_type = "callback_request"
    elif is_purchase:
        inquiry_type = "purchase_intent"
    elif is_quote:
        inquiry_type = "pricing_quote"
    elif has_contact:
        inquiry_type = "contact_lead"
    else:
        inquiry_type = "general_inquiry"

    clean_excerpt = user_message.strip()[:250]
    if extracted_email:
        clean_excerpt = clean_excerpt.replace(extracted_email, "[email provided]")
    if extracted_phone:
        clean_excerpt = clean_excerpt.replace(extracted_phone, "[phone provided]")

    contact_parts = []
    if extracted_email:
        contact_parts.append(extracted_email)
    if extracted_phone:
        contact_parts.append(extracted_phone)

    return {
        "captured": True,
        "inquiry_type": inquiry_type,
        "customer_name": extracted_name or "Prospective Customer",
        "extracted_name": extracted_name,
        "clean_username": clean_username,
        "contact_info": ", ".join(contact_parts) if contact_parts else None,
        "has_email": bool(extracted_email),
        "has_phone": bool(extracted_phone),
        "has_contact": has_contact,
        "is_high_intent": has_high_intent,
        "email": extracted_email,
        "phone": extracted_phone,
        "clean_excerpt": clean_excerpt,
    }


def _persist_lead_sync(bot_id: str, session_id: str, detected: dict) -> Optional[dict]:
    """Synchronously inserts or merges a detected lead record into PostgreSQL `bot_leads`."""
    extracted_name = detected.get("extracted_name")
    extracted_email = detected.get("email")
    extracted_phone = detected.get("phone")
    clean_username = detected.get("clean_username") or "Customer"
    inquiry_type = detected.get("inquiry_type") or "general_inquiry"
    clean_excerpt = detected.get("clean_excerpt") or ""
    has_high_intent = bool(detected.get("is_high_intent"))

    try:
        with get_db_cursor(commit=True) as cur:
            cur.execute(
                """
                SELECT id, customer_name, customer_email, customer_phone, message_excerpt
                FROM bot_leads
                WHERE bot_id = %s AND session_id = %s
                ORDER BY created_at DESC LIMIT 1;
                """,
                (bot_id, session_id),
            )
            existing = cur.fetchone()

            fallback_name = "Prospective Customer"
            if existing:
                lead_id = existing["id"]
                merged_name = extracted_name or existing.get("customer_name") or fallback_name
                merged_email = extracted_email or existing.get("customer_email")
                merged_phone = extracted_phone or existing.get("customer_phone")
                cur.execute(
                    """
                    UPDATE bot_leads
                    SET customer_name = %s, customer_email = %s, customer_phone = %s,
                        inquiry_type = %s, message_excerpt = %s
                    WHERE id = %s;
                    """,
                    (merged_name, merged_email, merged_phone, inquiry_type, clean_excerpt, lead_id),
                )
            else:
                final_name = extracted_name or fallback_name
                merged_name = final_name
                merged_email = extracted_email
                merged_phone = extracted_phone
                cur.execute(
                    """
                    INSERT INTO bot_leads (
                        bot_id, customer_username, customer_name, customer_email,
                        customer_phone, session_id, inquiry_type, message_excerpt
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        bot_id,
                        clean_username,
                        final_name,
                        extracted_email,
                        extracted_phone,
                        session_id,
                        inquiry_type,
                        clean_excerpt,
                    ),
                )
                row = cur.fetchone()
                lead_id = row.get("id") if row else "new"

            contact_parts = []
            if merged_email:
                contact_parts.append(merged_email)
            if merged_phone:
                contact_parts.append(merged_phone)

            logging.info(
                "[Lead Capture] Recorded/Updated lead #%s for bot '%s' (Name: %s | Contact: %s | Type: %s)",
                lead_id,
                bot_id,
                merged_name,
                ", ".join(contact_parts) or "Pending (Awaiting user details)",
                inquiry_type,
            )
            return {
                "captured": True,
                "inquiry_type": inquiry_type,
                "customer_name": merged_name,
                "contact_info": ", ".join(contact_parts) if contact_parts else None,
                "has_email": bool(merged_email),
                "has_phone": bool(merged_phone),
                "has_contact": bool(merged_email or merged_phone),
                "is_high_intent": has_high_intent,
                "email": merged_email,
                "phone": merged_phone,
            }
    except Exception as e:
        logging.warning("[Lead Capture] Could not record lead: %s", e)
        return None


def _extract_and_log_lead(
    bot_id: str,
    session_id: str,
    customer_username: str,
    user_message: str,
) -> Optional[dict]:
    """
    Detects customer contact details (Name, Email, Phone) or explicit purchase/booking intent
    dynamically across all business verticals, and records or updates a lead entry in PostgreSQL (bot_leads).
    General informational queries (e.g. asking pricing, specifications, hours) are NOT treated as leads.
    """
    detected = _detect_lead_intent(customer_username, user_message)
    if not detected:
        return None
    return _persist_lead_sync(bot_id, session_id, detected)


def _check_and_log_lead(bot_id: str, customer_username: str, user_message: str, session_id: str = "") -> Optional[dict]:
    """Backward compatibility wrapper for _extract_and_log_lead."""
    return _extract_and_log_lead(bot_id=bot_id, session_id=session_id, customer_username=customer_username, user_message=user_message)


_BIZ_BOT_LLM = None


def _build_business_bot_llm():
    """
    Constructs an independent, low-TTFT streaming LLM chain for Business Bot sessions
    using `config.yaml -> business_bot.llm`, keeping RAG Workspace `_build_llm()` untouched.
    Preserves full multi-provider fallback hierarchy: Groq -> Google Gemini -> Azure OpenAI -> OpenAI.
    """
    global _BIZ_BOT_LLM
    if _BIZ_BOT_LLM is not None:
        return _BIZ_BOT_LLM

    try:
        with open("config/config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    biz_llm_cfg = (cfg.get("business_bot", {}) or {}).get("llm", {}) or {}
    temperature = float(biz_llm_cfg.get("temperature", 0.1))
    max_tokens = int(biz_llm_cfg.get("max_tokens", 900))
    configured_groq = list(biz_llm_cfg.get("groq_models") or [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-safeguard-20b",
    ])
    env_groq = (os.getenv("GROQ_AGENT_MODEL") or "").strip()
    if env_groq and env_groq not in configured_groq:
        configured_groq.insert(0, env_groq)

    groq_api_key = os.getenv("GROQ_API_KEY")
    google_api_key = os.getenv("GOOGLE_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    azure_model_key = os.getenv("AZURE_OPENAI_MODEL_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    raw_azure_endpoint = os.getenv("AZURE_OPENAI_MODEL_ENDPOINT") or os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_deployment = (
        os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
        or "gpt-5.4-nano"
    ).strip("\"'")
    azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01").strip("\"'")
    azure_model_version = os.getenv("AZURE_OPENAI_MODEL_VERSION", "2026-03-17").strip("\"'")

    llm_instances = []

    # 1. Groq Models (Primary, benchmarked lowest TTFT)
    if groq_api_key:
        from langchain_groq import ChatGroq
        for m in configured_groq:
            try:
                llm_instances.append(
                    ChatGroq(
                        model=m,
                        temperature=temperature,
                        api_key=groq_api_key,
                        groq_api_key=groq_api_key,
                        max_tokens=max_tokens,
                        max_retries=0,
                        request_timeout=15.0,
                        streaming=True,
                    )
                )
            except Exception:
                pass

    # 2. Gemini Models (Secondary fallback)
    if google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        for m in GEMINI_MODELS:
            try:
                llm_instances.append(
                    ChatGoogleGenerativeAI(
                        model=m,
                        temperature=temperature,
                        google_api_key=google_api_key,
                        max_output_tokens=max_tokens,
                        max_retries=0,
                        timeout=20.0,
                    )
                )
            except Exception:
                pass

    # 3. Azure OpenAI gpt-5.4-nano (Tertiary fallback)
    if azure_model_key and raw_azure_endpoint:
        try:
            from langchain_openai import AzureChatOpenAI
            clean_endpoint = raw_azure_endpoint.strip().rstrip("/")
            clean_endpoint = re.sub(r"/openai(?:/v\d+)?(?:/.*)?/?$", "", clean_endpoint, flags=re.IGNORECASE)
            clean_endpoint = re.sub(r"/responses/?$", "", clean_endpoint, flags=re.IGNORECASE)
            azure_kwargs = {
                "azure_endpoint": clean_endpoint,
                "api_key": azure_model_key,
                "azure_deployment": azure_deployment,
                "api_version": azure_api_version,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "max_retries": 1,
                "request_timeout": 25.0,
                "streaming": True,
            }
            if azure_model_version:
                azure_kwargs["model_version"] = azure_model_version
            llm_instances.append(AzureChatOpenAI(**azure_kwargs))
        except Exception as az_err:
            logging.warning("[Business Agent] Could not initialize AzureChatOpenAI fallback: %s", az_err)

    # 4. Standard OpenAI fallback
    if openai_api_key:
        try:
            from langchain_openai import ChatOpenAI
            llm_instances.append(
                ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=temperature,
                    api_key=openai_api_key,
                    max_tokens=max_tokens,
                    streaming=True,
                )
            )
        except Exception:
            pass

    if not llm_instances:
        raise ValueError("No LLM provider keys (Groq, Gemini, or Azure OpenAI) are configured.")

    chain = llm_instances[0].with_fallbacks(llm_instances[1:]) if len(llm_instances) > 1 else llm_instances[0]
    _BIZ_BOT_LLM = chain
    return _BIZ_BOT_LLM


class BusinessBotChatSession:
    """Manages chat execution for a deployed bot instance with hierarchical memory and token streaming."""

    def __init__(
        self,
        bot_id: str,
        session_id: str,
        customer_username: str = "Customer",
        customer_id: Optional[str] = None,
        bot_data: Optional[Dict[str, Any]] = None,
    ):
        self.bot_id = bot_id
        self.session_id = session_id
        self.customer_username = customer_username
        self.customer_id = customer_id
        t_bot0 = time.perf_counter()
        self.bot_data = bot_data if bot_data is not None else self._load_bot()
        self._bot_load_ms = (time.perf_counter() - t_bot0) * 1000.0
        self._is_first_turn = True
        self._rag_tool = None
        self._llm = None

    @property
    def rag_tool(self):
        if self._rag_tool is None:
            self._rag_tool = get_brochure_rag_tool(self.bot_id)
        return self._rag_tool

    @property
    def llm(self):
        if self._llm is None:
            self._llm = _build_business_bot_llm()
        return self._llm

    async def warm_up(self) -> None:
        """
        Safely prewarms LLM singleton and brochure RAG/Qdrant client caches in the background.
        Never raises or blocks chat availability if any remote dependency is degraded.
        """
        try:
            _ = self.llm
            await warm_bot_rag(self.bot_id)
        except Exception as e:
            logging.debug("[Business Agent Warmup] Non-fatal warmup note for '%s': %s", self.bot_id, e)

    def _load_bot(self) -> Dict[str, Any]:
        """Loads deployed bot metadata and dynamic system prompt from bot-isolated cache or PostgreSQL."""
        cached = get_cached_bot(self.bot_id)
        if cached is not None:
            return cached

        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT bot_id, business_name, business_summary, persona_name, dynamic_prompt,
                       initial_greeting, booking_contact, status
                FROM deployed_bots
                WHERE bot_id = %s
                LIMIT 1;
                """,
                (self.bot_id,),
            )
            row = cur.fetchone()
            if not row:
                raise ValueError(f"Deployed bot '{self.bot_id}' not found.")
            data = dict(row)
            set_cached_bot(self.bot_id, data)
            return data

    async def get_greeting(self) -> str:
        """Returns the bot's initial greeting."""
        greeting = self.bot_data.get("initial_greeting")
        if not greeting:
            greeting = f"Hello! Welcome to {self.bot_data.get('business_name')}. I am {self.bot_data.get('persona_name')}, your personal assistant. How can I help you today?"
        return greeting

    async def _get_history_and_summary(
        self,
        run_config: Optional[RunnableConfig] = None,
        stats_out: Optional[Dict[str, float]] = None,
    ) -> tuple[str, List[Any]]:
        """
        Retrieves bounded conversation history asynchronously using sliding-window + batched summarization:
        - Fetches conversation_summary + COUNT(*) + latest 10 messages (bounded DESC LIMIT 10) via asyncio.to_thread.
        - Batches LLM summarization only every 10 older messages beyond the 10-message verbatim window.
        Returns (prior_summary_str, history_messages).
        """
        t_hist_db0 = time.perf_counter()
        existing_summary = ""
        total_msgs = 0
        recent_messages = []

        def _sync_load_recent():
            with get_db_cursor(commit=False) as cur:
                cur.execute(
                    "SELECT conversation_summary FROM bot_chat_sessions WHERE session_id = %s LIMIT 1;",
                    (self.session_id,),
                )
                sess_row = cur.fetchone()
                summary_val = (sess_row.get("conversation_summary") or "").strip() if sess_row else ""

                cur.execute(
                    """
                    SELECT role, content, COUNT(*) OVER() AS total_cnt
                    FROM bot_messages
                    WHERE session_id = %s
                    ORDER BY id DESC
                    LIMIT 10;
                    """,
                    (self.session_id,),
                )
                rows = cur.fetchall() or []
                cnt = int(rows[0]["total_cnt"]) if rows else 0
                rows.reverse()
                return summary_val, cnt, rows

        try:
            existing_summary, total_msgs, recent_messages = await asyncio.to_thread(_sync_load_recent)
        except Exception as e:
            logging.warning("[Business Agent] Could not load message history: %s", e)
            if stats_out is not None:
                stats_out["hist_db_ms"] = (time.perf_counter() - t_hist_db0) * 1000.0
            return existing_summary, []

        hist_db_ms = (time.perf_counter() - t_hist_db0) * 1000.0
        sum_llm_ms = 0.0
        sum_db_ms = 0.0

        # Batched progressive summarization only at every 10th message past the 10-message window (or first overflow)
        new_summary = existing_summary
        should_summarize = (total_msgs > 10) and ((total_msgs - 10) % 10 == 1 or not existing_summary)
        if should_summarize:
            try:
                def _sync_load_older():
                    with get_db_cursor(commit=False) as cur:
                        cur.execute(
                            """
                            SELECT role, content
                            FROM bot_messages
                            WHERE session_id = %s
                            ORDER BY id ASC
                            LIMIT %s;
                            """,
                            (self.session_id, max(0, total_msgs - 10)),
                        )
                        return cur.fetchall() or []

                t_older0 = time.perf_counter()
                older_messages = await asyncio.to_thread(_sync_load_older)
                hist_db_ms += (time.perf_counter() - t_older0) * 1000.0

                older_text = "\n".join(
                    f"{'Customer' if m['role'] == 'human' else self.bot_data.get('persona_name', 'Assistant')}: {m['content']}"
                    for m in older_messages[-12:]
                )
                if older_text:
                    summary_prompt = (
                        f"Summarize the following earlier chat history between a customer and the assistant. "
                        f"Focus on key products mentioned, user questions answered, pricing discussed, and customer preferences. "
                        f"Keep it concise (1-2 short paragraphs or bullet points). Do not invent details.\n\n"
                        f"PREVIOUS SUMMARY:\n{existing_summary or 'None'}\n\n"
                        f"NEW MESSAGES TO INCORPORATE:\n{older_text[-3000:]}"
                    )
                    t_sum_start = time.perf_counter()
                    summary_resp = await self.llm.ainvoke([HumanMessage(content=summary_prompt)], config=run_config)
                    sum_llm_ms = (time.perf_counter() - t_sum_start) * 1000.0
                    new_summary = summary_resp.content if hasattr(summary_resp, "content") else str(summary_resp)
                    new_summary = new_summary.strip()
                    log_latency(
                        "CUSTOM_BOT_SUMMARY",
                        f"Session: '{self.session_id}' | Summarized {len(older_messages)} older turns in {sum_llm_ms:.1f}ms",
                    )

                    t_sum_db0 = time.perf_counter()
                    def _sync_save_summary():
                        with get_db_cursor(commit=True) as cur:
                            cur.execute(
                                "UPDATE bot_chat_sessions SET conversation_summary = %s WHERE session_id = %s;",
                                (new_summary, self.session_id),
                            )
                    await asyncio.to_thread(_sync_save_summary)
                    sum_db_ms = (time.perf_counter() - t_sum_db0) * 1000.0
            except Exception as sum_err:
                logging.warning("[Business Agent] Summarization notice: %s", sum_err)

        if stats_out is not None:
            stats_out["hist_db_ms"] = hist_db_ms
            stats_out["summarize_llm_ms"] = sum_llm_ms
            stats_out["summarize_db_ms"] = sum_db_ms

        history_objs = []
        for r in recent_messages:
            if r["role"] == "human":
                history_objs.append(HumanMessage(content=r["content"]))
            elif r["role"] == "ai":
                history_objs.append(AIMessage(content=r["content"]))

        return new_summary, history_objs

    @traceable(name="BusinessBot.stream_reply", run_type="chain")
    async def stream_reply(self, user_message: str) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Executes conversation turn:
        1. Checks lead capture intent.
        2. Retrieves brochure context directly and history summary.
        3. Enforces anti-loop and anti-greeting constraints.
        4. Streams tokens from LLM fallback hierarchy.
        5. Saves messages to PostgreSQL.
        6. Logs fine-grained response latency across all steps to logs/latency.log.
        """
        t_turn_start = time.perf_counter()
        trace_id = uuid.uuid4().hex[:10]
        is_cold = 1 if self._is_first_turn else 0
        self._is_first_turn = False
        rag_stats_sink: Dict[str, Any] = {}
        hist_stats: Dict[str, float] = {}

        # Build standardized LangSmith RunnableConfig for custom bot turn
        run_config: RunnableConfig = {
            "configurable": {
                "thread_id": self.session_id,
                "session_id": self.session_id,
                "bot_id": self.bot_id,
                "customer_id": self.customer_id or "anonymous",
                "trace_id": trace_id,
                "rag_stats_sink": rag_stats_sink,
            },
            "metadata": {
                "trace_id": trace_id,
                "bot_id": self.bot_id,
                "business_name": self.bot_data.get("business_name", ""),
                "persona_name": self.bot_data.get("persona_name", ""),
                "session_id": self.session_id,
                "customer_username": self.customer_username,
                "user_query": mask_pii(user_message[:120]),
                "channel": "customer_chat_websocket",
                "cold": is_cold,
            },
            "run_name": f"Custom Bot [{self.bot_data.get('business_name', 'Biz')}]: {mask_pii(user_message[:35])}",
            "tags": [
                "custom_bot",
                "business_assistant",
                f"bot:{self.bot_id}",
                f"session:{self.session_id}",
                f"business:{self.bot_data.get('business_name', 'Biz')}",
                f"trace:{trace_id}",
            ],
        }

        t_first_event: Optional[float] = None

        # Step 1: Pure CPU Lead Intent Detection (<0.2ms) + Conservative RAG Routing Decision (<0.2ms)
        t_lead_start = time.perf_counter()
        detected_lead = _detect_lead_intent(self.customer_username, user_message)
        lead_regex_ms = (time.perf_counter() - t_lead_start) * 1000.0
        lead_info = detected_lead

        t_intent0 = time.perf_counter()
        intent_decision = classify_bot_query_intent(
            query=user_message,
            has_history=not is_cold,
            lead_detected=bool(detected_lead),
        )
        intent_ms = (time.perf_counter() - t_intent0) * 1000.0

        if detected_lead:
            if t_first_event is None:
                t_first_event = time.perf_counter()
            yield {
                "type": "lead_alert",
                "lead_captured": True,
                "inquiry_type": detected_lead.get("inquiry_type"),
                "customer_name": detected_lead.get("customer_name") or "Prospective Customer",
                "contact_info": detected_lead.get("contact_info"),
                "has_contact": detected_lead.get("has_contact", False),
                "is_high_intent": detected_lead.get("is_high_intent", False),
            }

        # Immediate perceived speed event (< 20ms) matching actual routing path
        if t_first_event is None:
            t_first_event = time.perf_counter()
        if intent_decision.skip_rag:
            status_msg = "Recording your inquiry..." if intent_decision.intent == "LEAD_SUBMISSION" else "Reviewing conversation context..."
            yield {"type": "tool_status", "status": "thinking", "message": status_msg}
        else:
            yield {"type": "tool_status", "status": "searching", "message": "Searching brochures..."}

        # Step 2, 3, 4: Concurrent Execution of DB User Insert, Lead Persistence, Conditional Brochure RAG, and History Retrieval
        t_concurrent_start = time.perf_counter()

        async def _fetch_rag():
            if intent_decision.skip_rag:
                return "", 0.0
            t0 = time.perf_counter()
            try:
                res = await self.rag_tool.ainvoke(user_message, config=run_config)
            except Exception as e:
                logging.warning("[Business Agent] Tool invocation note: %s", e)
                res = ""
            return res, (time.perf_counter() - t0) * 1000.0

        async def _fetch_history():
            t0 = time.perf_counter()
            try:
                res = await self._get_history_and_summary(run_config=run_config, stats_out=hist_stats)
            except Exception as e:
                logging.warning("[Business Agent] History retrieval note: %s", e)
                res = ("", [])
            return res, (time.perf_counter() - t0) * 1000.0

        async def _save_user_db():
            t0 = time.perf_counter()
            try:
                def _sync_insert():
                    with get_db_cursor(commit=True) as cur:
                        cur.execute(
                            """
                            WITH sess AS (
                                INSERT INTO bot_chat_sessions (session_id, bot_id, customer_id, customer_name, turn_count, updated_at)
                                VALUES (%s, %s, %s, %s, 1, now())
                                ON CONFLICT (session_id) DO UPDATE
                                SET turn_count = bot_chat_sessions.turn_count + 1, updated_at = now()
                                RETURNING session_id
                            )
                            INSERT INTO bot_messages (session_id, role, content)
                            SELECT session_id, 'human', %s FROM sess;
                            """,
                            (self.session_id, self.bot_id, self.customer_id, self.customer_username, user_message),
                        )
                await asyncio.to_thread(_sync_insert)
            except Exception as e:
                logging.warning("[Business Agent] Failed saving human message: %s", e)
            return (time.perf_counter() - t0) * 1000.0

        async def _persist_lead_async():
            if not detected_lead:
                return None, 0.0
            t0 = time.perf_counter()
            persisted = await asyncio.to_thread(_persist_lead_sync, self.bot_id, self.session_id, detected_lead)
            return persisted, (time.perf_counter() - t0) * 1000.0

        rag_task = asyncio.create_task(_fetch_rag())
        hist_task = asyncio.create_task(_fetch_history())
        db_u_task = asyncio.create_task(_save_user_db())
        lead_db_task = asyncio.create_task(_persist_lead_async())

        (tool_context, rag_ms), ((prior_summary, history_messages), history_ms), db_user_ms, (persisted_lead, lead_db_ms) = await asyncio.gather(
            rag_task, hist_task, db_u_task, lead_db_task
        )
        if persisted_lead:
            lead_info = persisted_lead
        lead_ms = lead_regex_ms + lead_db_ms
        t_rag_done = time.perf_counter()
        concurrent_wall_ms = (t_rag_done - t_concurrent_start) * 1000.0
        t_prompt0 = time.perf_counter()

        if tool_context and "No brochures available" not in tool_context and "Collection not found" not in tool_context:
            logging.info("[Business Agent] Retrieved %d chars of brochure context in %.1fms", len(tool_context), rag_ms)

        # Prevent duplicate user turn if DB insert completed before history query
        if history_messages and isinstance(history_messages[-1], HumanMessage) and history_messages[-1].content.strip() == user_message.strip():
            history_messages.pop()

        # Fix 1 & Fix 5: Token Capping & Prompt Budget Protection
        # Prevents provider TPM rate-limit stalls (429s) and accelerates LLM TTFT (< 1.5s)
        if tool_context and len(tool_context) > 2000:
            tool_context = tool_context[:2000].rstrip() + "\n\n[Brochure context capped for brevity]"
        if len(history_messages) > 4:
            history_messages = history_messages[-4:]

        # Dynamic prompt budget protection: if stored prompt is oversized (> 3200 chars),
        # compress to preserve persona identity, voice, and guardrails without blowing up token limit
        base_prompt = self.bot_data.get("dynamic_prompt") or f"You are {self.bot_data.get('persona_name')} representing {self.bot_data.get('business_name')}."
        if len(base_prompt) > 3200:
            base_prompt = base_prompt[:2200].rstrip() + "\n\n[... Note: Core product specs are retrieved dynamically from verified brochure context ...]\n\n" + base_prompt[-800:].lstrip()

        # Build prompt messages
        system_content = base_prompt
        if tool_context and "No brochures available" not in tool_context and "Collection not found" not in tool_context:
            system_content += f"\n\n### VERIFIED BROCHURE KNOWLEDGE:\n{tool_context}"

        if prior_summary:
            system_content += f"\n\n### PRIOR CONVERSATION SUMMARY (Earlier Turns):\n{prior_summary[:400]}"

        sys_lower = system_content.lower()
        if not any(marker in sys_lower for marker in ("critical conversation flow rules", "anti-loop", "privacy shield", "no repeated greetings")):
            system_content += (
                "\n\n### CONVERSATION RULES:\n"
                "1. NO REPEATED GREETINGS: Never start ongoing replies with 'Hello'/'Hi'. Jump straight to answering.\n"
                "2. PRIVACY SHIELD: Never repeat/echo customer raw phone numbers or emails back.\n"
                "3. BOUNDARY: Decline out-of-scope queries politely and offer team follow-up."
            )

        if "RESPONSE STYLE" not in system_content:
            system_content += (
                "\n\n### RESPONSE STYLE:\n"
                "Keep answers crisp and concise by default (3-5 focused sentences or <=5 clean bullets). "
                "Provide detailed breakdowns or full specification tables ONLY when the customer explicitly asks for details, specs, or comparisons."
            )

        # Prompt size calculations
        sys_chars = len(system_content)
        sys_tokens = sys_chars // 4
        rag_chars = len(tool_context) if tool_context else 0
        rag_tokens = rag_chars // 4
        hist_chars = sum(len(m.content) for m in history_messages) + len(prior_summary or "")
        hist_tokens = hist_chars // 4
        user_chars = len(user_message)
        user_tokens = user_chars // 4
        total_input_chars = sys_chars + hist_chars + user_chars
        total_input_tokens = total_input_chars // 4

        messages = [
            SystemMessage(content=system_content),
            *history_messages,
            HumanMessage(content=user_message),
        ]
        prompt_build_ms = (time.perf_counter() - t_prompt0) * 1000.0

        # Step 5: Stream tokens from LLM and measure TTFT
        full_reply = ""
        first_token_time = None
        turn_ttft_ms = 0.0
        llm_ttft_ms = 0.0
        token_count = 0
        t_llm_start = time.perf_counter()

        try:
            async for chunk in self.llm.astream(messages, config=run_config):
                text_chunk = chunk.content if hasattr(chunk, "content") else str(chunk)
                if text_chunk:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        llm_ttft_ms = (first_token_time - t_llm_start) * 1000.0
                        turn_ttft_ms = (first_token_time - t_turn_start) * 1000.0
                        if t_first_event is None:
                            t_first_event = first_token_time
                    token_count += 1
                    full_reply += text_chunk
                    yield {"type": "token", "token": text_chunk, "chunk": text_chunk}
        except Exception as e:
            err_text = str(e).lower()
            from src.utils.rate_limiter import is_rate_limit_error
            is_rl = is_rate_limit_error(e) or any(m in err_text for m in ["rate limit", "rate_limit", "resource_exhausted", "429", "quota", "too many requests"])
            if is_rl:
                logging.warning("[Business Agent] 429 Rate limit hit in customer chat: %s", e)
                yield {
                    "type": "error",
                    "error_code": "llm_rate_limit",
                    "message": "We're experiencing high inquiry demand right now. Please wait a moment and try asking again.",
                }
            else:
                logging.exception("[Business Agent] Streaming generation error: %s", e)
                yield {
                    "type": "error",
                    "error_code": "generation_failed",
                    "message": "The assistant is temporarily unavailable. Please try again in a few moments.",
                }
            return

        llm_stream_ms = (time.perf_counter() - t_llm_start) * 1000.0
        if first_token_time is None:
            llm_ttft_ms = llm_stream_ms
            turn_ttft_ms = (time.perf_counter() - t_turn_start) * 1000.0
        stream_ms = (time.perf_counter() - first_token_time) * 1000.0 if first_token_time else 0.0

        # Step 6: Save AI reply to PostgreSQL via threadpool (reliably awaited before done)
        t_db_ai_start = time.perf_counter()
        if full_reply.strip():
            saved_reply = full_reply
            if lead_info:
                if lead_info.get("email") and lead_info["email"] in saved_reply:
                    saved_reply = saved_reply.replace(lead_info["email"], "[contact info recorded]")
                if lead_info.get("phone") and lead_info["phone"] in saved_reply:
                    saved_reply = saved_reply.replace(lead_info["phone"], "[contact info recorded]")
            try:
                def _sync_save_ai():
                    with get_db_cursor(commit=True) as cur:
                        cur.execute(
                            """
                            INSERT INTO bot_messages (session_id, role, content)
                            VALUES (%s, 'ai', %s);
                            """,
                            (self.session_id, saved_reply),
                        )
                await asyncio.to_thread(_sync_save_ai)
            except Exception as e:
                logging.warning("[Business Agent] Failed saving AI message: %s", e)
        db_ai_ms = (time.perf_counter() - t_db_ai_start) * 1000.0

        # Step 7: Calculate non-overlapping critical-path vs component metrics
        t_turn_end = time.perf_counter()
        total_duration_ms = (t_turn_end - t_turn_start) * 1000.0
        hist_db_ms = hist_stats.get("hist_db_ms", 0.0)
        summarize_llm_ms = hist_stats.get("summarize_llm_ms", 0.0)
        summarize_db_ms = hist_stats.get("summarize_db_ms", 0.0)

        # Component DB sum vs exposed critical-path DB time (lead_db now runs concurrently with RAG!)
        db_component_ms = lead_db_ms + hist_db_ms + db_user_ms + summarize_db_ms + db_ai_ms
        db_critical_ms = max(0.0, concurrent_wall_ms - rag_ms - summarize_llm_ms) + db_ai_ms
        total_db_ms = db_critical_ms
        tokens_per_sec = (token_count / (stream_ms / 1000.0)) if stream_ms > 0 else 0.0

        emb_ms = float(rag_stats_sink.get("emb_ms", 0.0))
        qdrant_ms = float(rag_stats_sink.get("qdrant_ms", 0.0))
        rag_cache_hit = int(rag_stats_sink.get("rag_cache_hit", 0))
        emb_cache_hit = int(rag_stats_sink.get("emb_cache_hit", 0))

        first_event_ms = (t_first_event - t_turn_start) * 1000.0 if t_first_event else 0.0
        rag_done_rel_ms = (t_rag_done - t_turn_start) * 1000.0
        llm_sent_rel_ms = (t_llm_start - t_turn_start) * 1000.0
        first_token_rel_ms = (first_token_time - t_turn_start) * 1000.0 if first_token_time else 0.0

        # Per-request PERF telemetry with trace_id
        log_perf_kv(
            "chat_turn",
            trace_id=trace_id,
            bot_id=self.bot_id,
            cold=is_cold,
            intent=intent_decision.intent,
            rag_skipped=1 if intent_decision.skip_rag else 0,
            turn_ttft_ms=round(turn_ttft_ms, 1),
            llm_ttft_ms=round(llm_ttft_ms, 1),
            rag_ms=round(rag_ms, 1),
            rag_wall_ms=round(concurrent_wall_ms, 1),
            emb_ms=round(emb_ms, 1),
            qdrant_ms=round(qdrant_ms, 1),
            llm_ms=round(llm_stream_ms, 1),
            stream_ms=round(stream_ms, 1),
            history_ms=round(history_ms, 1),
            summarize_ms=round(summarize_llm_ms, 1),
            prompt_build_ms=round(prompt_build_ms, 1),
            db_user_ms=round(db_user_ms, 1),
            db_ai_ms=round(db_ai_ms, 1),
            db_critical_ms=round(db_critical_ms, 1),
            db_component_ms=round(db_component_ms, 1),
            total_ms=round(total_duration_ms, 1),
            tokens=token_count,
            tok_sec=round(tokens_per_sec, 1),
        )
        log_perf_kv(
            "prompt_breakdown",
            trace_id=trace_id,
            sys_chars=sys_chars,
            sys_tokens=sys_tokens,
            rag_chars=rag_chars,
            rag_tokens=rag_tokens,
            hist_chars=hist_chars,
            hist_tokens=hist_tokens,
            user_chars=user_chars,
            user_tokens=user_tokens,
            total_input_chars=total_input_chars,
            total_input_tokens=total_input_tokens,
        )
        log_perf_kv(
            "timeline",
            trace_id=trace_id,
            t_request=0.0,
            t_first_event_ms=round(first_event_ms, 1),
            t_rag_done_ms=round(rag_done_rel_ms, 1),
            t_llm_sent_ms=round(llm_sent_rel_ms, 1),
            t_first_token_ms=round(first_token_rel_ms, 1),
            t_done_ms=round(total_duration_ms, 1),
        )
        log_perf_kv(
            "db",
            trace_id=trace_id,
            bot_load_ms=round(self._bot_load_ms, 1),
            lead_ms=round(lead_ms, 1),
            lead_db_ms=round(lead_db_ms, 1),
            user_insert_ms=round(db_user_ms, 1),
            hist_db_ms=round(hist_db_ms, 1),
            summarize_db_ms=round(summarize_db_ms, 1),
            ai_insert_ms=round(db_ai_ms, 1),
            db_critical_ms=round(db_critical_ms, 1),
            db_component_ms=round(db_component_ms, 1),
            cached=0,
            concurrent_with_rag=1,
        )

        latency_stats = {
            "trace_id": trace_id,
            "cold": is_cold,
            "total_ms": round(total_duration_ms, 1),
            "ttft_ms": round(turn_ttft_ms, 1),
            "turn_ttft_ms": round(turn_ttft_ms, 1),
            "llm_ttft_ms": round(llm_ttft_ms, 1),
            "rag_ms": round(rag_ms, 1),
            "rag_wall_ms": round(concurrent_wall_ms, 1),
            "emb_ms": round(emb_ms, 1),
            "qdrant_ms": round(qdrant_ms, 1),
            "llm_ms": round(llm_stream_ms, 1),
            "stream_ms": round(stream_ms, 1),
            "history_ms": round(history_ms, 1),
            "summarize_ms": round(summarize_llm_ms, 1),
            "prompt_build_ms": round(prompt_build_ms, 1),
            "lead_ms": round(lead_ms, 1),
            "intent": intent_decision.intent,
            "intent_ms": round(intent_ms, 1),
            "rag_skipped": 1 if intent_decision.skip_rag else 0,
            "bot_load_ms": round(self._bot_load_ms, 1),
            "db_ms": round(total_db_ms, 1),
            "db_critical_ms": round(db_critical_ms, 1),
            "db_component_ms": round(db_component_ms, 1),
            "rag_cache_hit": rag_cache_hit,
            "emb_cache_hit": emb_cache_hit,
            "tokens": token_count,
            "tokens_per_sec": round(tokens_per_sec, 1),
        }

        # Structured latency log entry directly into logs/latency.log and dated session log
        log_latency(
            "CUSTOM_BOT",
            f"Trace: {trace_id} | Cold: {is_cold} | Bot: '{self.bot_id}' | Business: '{self.bot_data.get('business_name', '')}' | Session: '{self.session_id}' | "
            f"Total: {total_duration_ms:.1f}ms | TTFT: {turn_ttft_ms:.1f}ms (LLM TTFT: {llm_ttft_ms:.1f}ms) | "
            f"RAG: {rag_ms:.1f}ms (Emb: {emb_ms:.1f}ms, Qdrant: {qdrant_ms:.1f}ms) | "
            f"LLM: {llm_stream_ms:.1f}ms ({token_count} chunks @ {tokens_per_sec:.1f} tok/s) | "
            f"History: {history_ms:.1f}ms | DB_crit: {db_critical_ms:.1f}ms (DB_sum: {db_component_ms:.1f}ms)"
        )

        yield {
            "type": "done",
            "full_reply": full_reply,
            "latency": latency_stats,
        }

