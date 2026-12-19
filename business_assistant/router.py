import asyncio
import base64
import json
import os
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Optional
import httpx
import yaml
try:
    import pymupdf as fitz
except ImportError:
    import fitz  # PyMuPDF fallback
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from business_assistant.agent import BusinessBotChatSession
from business_assistant.architect import MasterArchitectInterview
from business_assistant.cache import get_cached_bot, set_cached_bot, invalidate_bot_cache
from business_assistant.prompts import generate_dynamic_prompt_with_azure
from business_assistant.scraper import scrape_single_url, scrape_multiple_urls
from src.auth import (
    get_current_admin,
    get_current_user_optional,
    decode_access_token,
)
from src.database.db import get_db_cursor
from src.logger import logging
from src.utils.perf import log_perf_kv
from src.components.vector_store import VectorStore
from src.utils.security_rate_limiter import rate_limit
from src.utils.ws_manager import (
    WS_IDLE_TIMEOUT_SECONDS,
    register_ws_connection,
    spawn_ws_ping_task,
    unregister_ws_connection,
)
from langchain_core.documents import Document
from src.utils.helpers import read_template

router = APIRouter(tags=["Business Assistant"])

# Store in-memory active interviews by interview_id
_active_interviews: dict[str, MasterArchitectInterview] = {}
# Active bot existence cache to avoid repeated DB roundtrips on customer bot page
_ACTIVE_BOT_IDS_CACHE: set[str] = set()


def get_business_bot_config() -> dict:
    try:
        with open("config/config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        bot_cfg = cfg.get("business_bot", {})
        brochure_cfg = bot_cfg.get("brochure", {})
        return {
            "max_file_size_mb": int(brochure_cfg.get("max_file_size_mb", 30)),
            "max_files_count": int(brochure_cfg.get("max_files_count", 5)),
            "enable_vision_ocr": bool(brochure_cfg.get("enable_vision_ocr", True)),
            "primary_vision_provider": str(brochure_cfg.get("primary_vision_provider", "azure")),
            "vision_model": str(brochure_cfg.get("vision_model", "gpt-5.4-nano")),
            "fallback_vision_provider": str(brochure_cfg.get("fallback_vision_provider", "gemini")),
            "max_ocr_pages_per_doc": int(brochure_cfg.get("max_ocr_pages_per_doc", 15)),
            "min_text_chars_for_ocr": int(brochure_cfg.get("min_text_chars_for_ocr", 80)),
            "allowed_extensions": list(brochure_cfg.get("allowed_extensions", [".pdf"])),
            "max_pages_count": int(bot_cfg.get("website", {}).get("max_pages_count", 5)),
            "scrape_timeout_seconds": float(bot_cfg.get("website", {}).get("scrape_timeout_seconds", 15.0)),
        }
    except Exception as e:
        logging.warning("Could not read business_bot config, using defaults: %s", e)
        return {
            "max_file_size_mb": 30,
            "max_files_count": 5,
            "enable_vision_ocr": True,
            "primary_vision_provider": "azure",
            "vision_model": "gpt-5.4-nano",
            "fallback_vision_provider": "gemini",
            "max_ocr_pages_per_doc": 15,
            "min_text_chars_for_ocr": 80,
            "allowed_extensions": [".pdf"],
            "max_pages_count": 5,
            "scrape_timeout_seconds": 15.0,
        }


VISION_OCR_PROMPT = (
    "You are an expert document OCR engine. Transcribe all text, product names, "
    "descriptions, pricing, discounts, tables, specifications, and contact info visible "
    "on this brochure page in clean, structured markdown. Do NOT invent facts. "
    "If there is no text or only decorative graphics, reply with nothing."
)


class FatalVisionError(Exception):
    """Raised when a vision provider fails with a permanent non-retryable error (e.g. 400 decommissioned, 401, 404, 429 quota)."""
    pass


async def _call_vision_provider(
    provider: str,
    image_bytes: bytes,
    filename: str,
    page_num: int,
    model: str = "gpt-5.4-nano",
) -> str:
    """Executes a single vision OCR call against the specified provider."""
    provider = provider.lower()
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    # 1. Azure OpenAI (gpt-5.4-nano)
    if provider == "azure":
        azure_key = os.getenv("AZURE_OPENAI_MODEL_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
        raw_endpoint = os.getenv("AZURE_OPENAI_MODEL_ENDPOINT") or os.getenv("AZURE_OPENAI_ENDPOINT")
        if not azure_key or not raw_endpoint:
            raise FatalVisionError("Azure OpenAI credentials not configured.")

        clean_endpoint = raw_endpoint.strip().rstrip("/")
        clean_endpoint = re.sub(r"/openai(?:/v\d+)?(?:/.*)?/?$", "", clean_endpoint, flags=re.IGNORECASE)
        clean_endpoint = re.sub(r"/responses/?$", "", clean_endpoint, flags=re.IGNORECASE)
        deployment = (
            os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
            or model
            or "gpt-5.4-nano"
        ).strip("\"'")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01").strip("\"'")

        url = f"{clean_endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_OCR_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
                        }
                    ]
                }
            ],
            "temperature": 0.1,
            "max_completion_tokens": 1024,
        }
        headers = {"api-key": azure_key, "Content-Type": "application/json"}

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"] or ""
                logging.info("[Azure Vision OCR] Extracted %d chars from %s (page %d)", len(content), filename, page_num)
                return content.strip()
            elif resp.status_code in (400, 401, 403, 404, 429):
                raise FatalVisionError(f"Azure HTTP {resp.status_code}: {resp.text[:150]}")
            else:
                logging.warning("Azure Vision HTTP %d for %s (page %d): %s", resp.status_code, filename, page_num, resp.text[:100])
                return ""

    # 2. Google Gemini Flash
    elif provider == "gemini":
        google_key = os.getenv("GOOGLE_API_KEY")
        if not google_key:
            raise FatalVisionError("GOOGLE_API_KEY not configured.")

        gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={google_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": VISION_OCR_PROMPT},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_image}}
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024}
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                content = parts[0].get("text", "") if parts else ""
                logging.info("[Gemini Vision OCR] Extracted %d chars from %s (page %d)", len(content), filename, page_num)
                return content.strip()
            elif resp.status_code in (400, 401, 403, 404, 429):
                raise FatalVisionError(f"Gemini HTTP {resp.status_code}: {resp.text[:150]}")
            else:
                logging.warning("Gemini Vision HTTP %d for %s (page %d): %s", resp.status_code, filename, page_num, resp.text[:100])
                return ""

    # 3. Groq (Legacy or alternate)
    elif provider == "groq":
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise FatalVisionError("GROQ_API_KEY not configured.")

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}}
                    ]
                }
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"] or ""
                return content.strip()
            elif resp.status_code in (400, 401, 403, 404, 429):
                raise FatalVisionError(f"Groq HTTP {resp.status_code}: {resp.text[:150]}")
            else:
                return ""

    raise FatalVisionError(f"Unknown vision provider: {provider}")


class VisionCircuitBreaker:
    """Manages multi-tier vision fallbacks and halts runaway API loops on fatal errors."""

    def __init__(
        self,
        primary_provider: str = "azure",
        fallback_provider: Optional[str] = "gemini",
        vision_model: str = "gpt-5.4-nano",
        max_ocr_pages: int = 15,
    ):
        self.primary = (primary_provider or "azure").strip().lower()
        self.fallback = (fallback_provider or "gemini").strip().lower() if fallback_provider else None
        self.vision_model = vision_model
        self.max_ocr_pages = max_ocr_pages
        self.primary_failed = False
        self.fallback_failed = False
        self.circuit_tripped = False
        self.ocr_count = 0

    def is_active(self) -> bool:
        return (not self.circuit_tripped) and (self.ocr_count < self.max_ocr_pages)

    def current_provider(self) -> Optional[str]:
        if self.circuit_tripped:
            return None
        if not self.primary_failed:
            return self.primary
        if not self.fallback_failed and self.fallback:
            return self.fallback
        return None

    async def extract_ocr(self, image_bytes: bytes, filename: str, page_num: int) -> str:
        if not self.is_active():
            return ""

        provider = self.current_provider()
        if not provider:
            return ""

        try:
            text = await _call_vision_provider(provider, image_bytes, filename, page_num, self.vision_model)
            if text:
                self.ocr_count += 1
            return text
        except FatalVisionError as fatal_err:
            logging.warning("[Vision OCR] Fatal failure on provider '%s' (%s).", provider, fatal_err)
            if provider == self.primary and self.fallback and not self.fallback_failed:
                self.primary_failed = True
                fallback_prov = self.fallback
                logging.info(
                    "[Vision OCR] Instantly failing over to fallback provider '%s' for %s (page %d).",
                    fallback_prov,
                    filename,
                    page_num,
                )
                try:
                    fb_text = await _call_vision_provider(fallback_prov, image_bytes, filename, page_num, self.vision_model)
                    if fb_text:
                        self.ocr_count += 1
                    return fb_text
                except Exception as fb_err:
                    self.fallback_failed = True
                    self.circuit_tripped = True
                    logging.warning(
                        "[Vision OCR] Fallback provider '%s' also failed (%s). Tripping Vision Circuit Breaker for remaining pages (using pure digital text).",
                        fallback_prov,
                        fb_err,
                    )
                    return ""
            else:
                self.circuit_tripped = True
                logging.warning(
                    "[Vision OCR] Vision Circuit Breaker tripped for remaining pages (continuing cleanly with native digital text)."
                )
                return ""
        except Exception as exc:
            logging.warning("[Vision OCR] Transient note on %s (page %d): %s", filename, page_num, exc)
            return ""


async def extract_text_with_groq_vision(
    image_bytes: bytes,
    filename: str,
    page_num: int,
    model: str = "llama-3.2-11b-vision-preview",
) -> str:
    """Backward-compatible helper invoking resilient vision provider."""
    breaker = VisionCircuitBreaker(primary_provider="azure", fallback_provider="gemini", vision_model="gpt-5.4-nano")
    return await breaker.extract_ocr(image_bytes, filename, page_num)


# ═══════════════════════════════════════════════════════════════════
#  PAGES
# ═══════════════════════════════════════════════════════════════════

@router.get("/builder", response_class=HTMLResponse)
async def builder_page(request: Request):
    """Admin bot creation wizard page. Guarded: redirects unauthenticated users."""
    user = await get_current_user_optional(request)
    if not user:
        return RedirectResponse(url="/?action=login&role=admin", status_code=303)
    if user.get("role") != "admin":
        return RedirectResponse(url="/?action=register_admin&role=admin", status_code=303)
    try:
        return read_template("builder.html")
    except Exception as e:
        logging.error("Failed rendering builder.html: %s", e)
        raise HTTPException(status_code=500, detail="Could not load builder page")


@router.get("/admin-dashboard", response_class=HTMLResponse)
async def admin_dashboard_page(request: Request):
    """Admin control center page. Guarded: redirects non-admins."""
    user = await get_current_user_optional(request)
    if not user:
        return RedirectResponse(url="/?action=login&role=admin", status_code=303)
    if user.get("role") != "admin":
        return RedirectResponse(url="/?action=register_admin&role=admin", status_code=303)
    try:
        return read_template("admin_dashboard.html")
    except Exception as e:
        logging.error("Failed rendering admin_dashboard.html: %s", e)
        raise HTTPException(status_code=500, detail="Could not load admin dashboard")


@router.get("/bot/{bot_id}", response_class=HTMLResponse)
async def customer_bot_page(bot_id: str):
    """Customer chat page for a deployed bot instance."""
    if bot_id not in _ACTIVE_BOT_IDS_CACHE:
        with get_db_cursor(commit=False) as cur:
            cur.execute("SELECT bot_id FROM deployed_bots WHERE bot_id = %s LIMIT 1", (bot_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Bot not found")
        _ACTIVE_BOT_IDS_CACHE.add(bot_id)
    try:
        return read_template("business_chat.html")
    except Exception as e:
        logging.error("Failed rendering business_chat.html: %s", e)
        raise HTTPException(status_code=500, detail="Could not load chat page")


# ═══════════════════════════════════════════════════════════════════
#  PUBLIC APIs
# ═══════════════════════════════════════════════════════════════════

@router.get("/api/business-bot/public/list")
async def public_bot_list():
    """Lists all active deployed bots for the landing page marketplace."""
    try:
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT bot_id, business_name, persona_name, business_summary,
                       admin_id, website_url, created_at
                FROM deployed_bots
                WHERE status = 'active'
                ORDER BY created_at DESC;
                """
            )
            rows = cur.fetchall() or []
            return [
                {
                    "id": r["bot_id"],
                    "bot_id": r["bot_id"],
                    "business_name": r["business_name"],
                    "persona_name": r["persona_name"],
                    "summary": r["business_summary"] or f"Customer assistant for {r['business_name']}",
                    "business_summary": r["business_summary"] or f"Customer assistant for {r['business_name']}",
                    "admin_id": str(r["admin_id"]) if r.get("admin_id") else "",
                    "website_url": r.get("website_url") or "",
                    "created_at": r["created_at"].isoformat() if r.get("created_at") else "",
                }
                for r in rows
            ]
    except Exception as e:
        logging.exception("Failed fetching public bots list")
        return []


@router.get("/api/business-bot/bot/{bot_id}")
@router.get("/api/business-bot/public/get/{bot_id}")
async def get_bot_metadata(bot_id: str):
    """Fetches public metadata for a specific deployed bot."""
    with get_db_cursor(commit=False) as cur:
        cur.execute(
            """
            SELECT bot_id, business_name, persona_name, business_summary,
                   initial_greeting, booking_contact, website_url
            FROM deployed_bots
            WHERE bot_id = %s LIMIT 1;
            """,
            (bot_id,),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Bot not found")
        data = dict(row)
        data["id"] = data["bot_id"]
        return {
            "success": True,
            "bot": data,
            **data,
        }


@router.get("/api/business-bot/config")
@router.get("/api/business-bot/admin/config")
async def api_get_business_bot_config():
    """Returns dynamic configuration parameters for business bot creation, brochure uploads, and scraping."""
    return {
        "success": True,
        "config": get_business_bot_config(),
    }


# ═══════════════════════════════════════════════════════════════════
#  ADMIN APIs (Guarded by get_current_admin)
# ═══════════════════════════════════════════════════════════════════

class ScrapeUrlRequest(BaseModel):
    url: Optional[str] = None
    urls: Optional[List[str]] = None


@router.post("/api/business-bot/scrape-url", dependencies=[Depends(rate_limit(6, 60, "admin_scrape_url"))])
@router.post("/api/business-bot/admin/scrape-url", dependencies=[Depends(rate_limit(6, 60, "admin_scrape_url"))])
async def api_scrape_url(body: ScrapeUrlRequest, admin: dict = Depends(get_current_admin)):
    """Scrapes one or multiple webpages without recursive link crawling."""
    urls_to_scrape = []
    if body.urls:
        urls_to_scrape.extend(body.urls)
    if body.url:
        urls_to_scrape.append(body.url)

    bot_cfg = get_business_bot_config()
    result = await scrape_multiple_urls(
        urls_to_scrape,
        timeout=bot_cfg["scrape_timeout_seconds"],
        max_pages=bot_cfg["max_pages_count"],
    )
    return result


def _split_text_into_chunks(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    chunks = []
    clean = (text or "").strip()
    if not clean:
        return chunks
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(clean):
        c = clean[start : start + chunk_size].strip()
        if len(c) >= 20:
            chunks.append(c)
        start += step
    return chunks


@router.post("/api/business-bot/upload-brochures")
@router.post("/api/business-bot/admin/upload-brochures")
async def api_upload_brochures(
    files: List[UploadFile] = File(...),
    bot_id: Optional[str] = Form(None),
    admin: dict = Depends(get_current_admin),
):
    """
    Validates up to max_files PDFs (max max_file_size_mb each).
    Extracts digital text + optional Groq Vision OCR for images/scans,
    synthesizes context for Master Architect and indexes into Qdrant collection biz_{bot_id}.
    """
    bot_cfg = get_business_bot_config()
    max_files = bot_cfg["max_files_count"]
    max_size_mb = bot_cfg["max_file_size_mb"]
    enable_vision = bot_cfg["enable_vision_ocr"]
    vision_model = bot_cfg["vision_model"]
    primary_prov = bot_cfg.get("primary_vision_provider", "azure")
    fallback_prov = bot_cfg.get("fallback_vision_provider", "gemini")
    max_ocr_pages = bot_cfg.get("max_ocr_pages_per_doc", 15)
    min_text_chars = bot_cfg.get("min_text_chars_for_ocr", 80)
    allowed_exts = tuple(bot_cfg["allowed_extensions"])

    if len(files) > max_files:
        raise HTTPException(status_code=400, detail=f"Maximum {max_files} brochure PDFs allowed.")

    if bot_id:
        with get_db_cursor(commit=False) as cur:
            cur.execute("SELECT admin_id FROM deployed_bots WHERE bot_id = %s LIMIT 1", (bot_id,))
            bot_row = cur.fetchone()
            if bot_row and str(bot_row.get("admin_id")) != str(admin["id"]):
                logging.warning("Unauthorized brochure upload attempt by admin %s on bot %s", admin["id"], bot_id)
                raise HTTPException(status_code=403, detail="Forbidden: You do not own this business assistant.")

    assigned_bot_id = bot_id or f"bot_{uuid.uuid4().hex[:8]}"
    collection_name = f"biz_{assigned_bot_id}"

    extracted_chunks = []
    attachments_meta = []
    all_docs = []

    # Resilient multi-tier vision circuit breaker for this upload job
    breaker = VisionCircuitBreaker(
        primary_provider=primary_prov,
        fallback_provider=fallback_prov,
        vision_model=vision_model,
        max_ocr_pages=max_ocr_pages,
    )

    for file in files:
        from src.utils.file_helper import sanitize_filename, validate_magic_bytes
        clean_filename = sanitize_filename(file.filename or "brochure.pdf")
        if not clean_filename.lower().endswith(allowed_exts):
            raise HTTPException(
                status_code=400,
                detail=f"File '{file.filename}' is not supported. Allowed formats: {', '.join(allowed_exts)}.",
            )

        # Stream chunked reads (64KB chunks) with strict size accumulator
        chunk_size = 64 * 1024
        chunks = []
        total_size = 0
        max_bytes = int(max_size_mb * 1024 * 1024)
        first_chunk = True

        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{clean_filename}' exceeds the maximum allowed size of {max_size_mb}MB.",
                )
            if first_chunk:
                if not validate_magic_bytes(chunk, clean_filename):
                    raise HTTPException(
                        status_code=400,
                        detail=f"File '{clean_filename}' signature does not match valid PDF document format.",
                    )
                first_chunk = False
            chunks.append(chunk)

        if total_size == 0:
            raise HTTPException(status_code=400, detail=f"File '{clean_filename}' is empty.")

        content_bytes = b"".join(chunks)
        size_mb = total_size / (1024 * 1024)

        # Extract text via PyMuPDF + Smart Multi-Tier Vision OCR
        file_text = ""
        try:
            doc = fitz.open(stream=content_bytes, filetype="pdf")
            if doc.page_count > 150:
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{clean_filename}' exceeds the 150-page limit (document contains {doc.page_count} pages).",
                )
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text() or ""
                images_on_page = page.get_images()
                has_images = len(images_on_page) > 0
                clean_text = page_text.strip()
                # Smart OCR: only invoke vision if page is truly sparse (< min_text_chars) with images
                is_sparse_text = len(clean_text) < min_text_chars

                ocr_text = ""
                if enable_vision and breaker.is_active() and has_images and is_sparse_text:
                    try:
                        pix = page.get_pixmap(dpi=150)
                        img_bytes = pix.tobytes("jpeg")
                        ocr_text = await breaker.extract_ocr(img_bytes, file.filename, page_num)
                    except Exception as ocr_err:
                        logging.warning("Page pixmap/OCR failed for %s (page %d): %s", file.filename, page_num, ocr_err)

                combined_page_text = clean_text
                if ocr_text:
                    if combined_page_text:
                        combined_page_text = f"{combined_page_text}\n\n[Visual Content / Image OCR]:\n{ocr_text}"
                    else:
                        combined_page_text = ocr_text

                file_text += combined_page_text + "\n"
                if combined_page_text.strip():
                    text_chunks = _split_text_into_chunks(combined_page_text, chunk_size=800, overlap=150)
                    for c in text_chunks:
                        all_docs.append(
                            Document(
                                page_content=c,
                                metadata={
                                    "source": file.filename,
                                    "page": page_num,
                                    "bot_id": assigned_bot_id,
                                },
                            )
                        )
            extracted_chunks.append(f"=== BROCHURE: {file.filename} ===\n{file_text[:8000]}")
        except Exception as pdf_err:
            logging.warning("PyMuPDF extraction note for %s: %s", file.filename, pdf_err)

        attachments_meta.append({
            "filename": file.filename,
            "size_mb": round(size_mb, 2),
            "collection": collection_name,
        })

    # Ingest into Qdrant collection with rate limit resilience
    rag_indexed = False
    rag_warning = None
    if all_docs:
        try:
            vs = VectorStore(collection_name=collection_name)
            vs.add_documents(chunks=all_docs)
            rag_indexed = True
            invalidate_bot_cache(assigned_bot_id)
            logging.info("Successfully indexed %d chunks for collection %s", len(all_docs), collection_name)
        except Exception as ing_err:
            logging.warning(
                "Vector store ingestion note for %s: %s (continuing in prompt-context synthesis mode)",
                collection_name,
                ing_err,
            )
            rag_indexed = False
            rag_warning = "Vector indexing temporarily rate-limited; operating in prompt-context synthesis mode."

    combined_text = "\n\n".join(extracted_chunks)
    return {
        "success": True,
        "bot_id": assigned_bot_id,
        "attachments": attachments_meta,
        "rag_indexed": rag_indexed,
        "warning": rag_warning,
        "extracted_brochures_text": combined_text[:16000],
    }


class GeneratePromptRequest(BaseModel):
    business_name: str
    persona_name: str
    website_url: Optional[str] = ""
    website_summary: Optional[str] = ""
    brochures_summary: Optional[str] = ""
    finalized_blueprint: Optional[dict] = None
    blueprint: Optional[dict] = None
    booking_contact: Optional[str] = ""


@router.post("/api/business-bot/generate-prompt")
@router.post("/api/business-bot/admin/generate-prompt")
async def api_generate_prompt(body: GeneratePromptRequest, admin: dict = Depends(get_current_admin)):
    """Invokes Azure OpenAI (gpt-5.4-nano) to synthesize the Master System Prompt."""
    try:
        blueprint_data = body.finalized_blueprint or body.blueprint or {}
        prompt = await generate_dynamic_prompt_with_azure(
            business_name=body.business_name,
            persona_name=body.persona_name,
            website_url=body.website_url or "",
            website_summary=body.website_summary or "",
            brochures_summary=body.brochures_summary or "",
            finalized_blueprint=blueprint_data,
            booking_contact=body.booking_contact or "",
        )
        return {"success": True, "prompt": prompt, "dynamic_prompt": prompt}
    except Exception as e:
        logging.exception("Failed generating dynamic prompt")
        raise HTTPException(status_code=500, detail=str(e))


class DeployBotRequest(BaseModel):
    bot_id: str
    business_name: str
    persona_name: str
    business_summary: Optional[str] = ""
    summary: Optional[str] = ""
    website_url: Optional[str] = ""
    website_data: Optional[dict] = {}
    pdf_attachments: Optional[list] = []
    finalized_blueprint: Optional[dict] = {}
    dynamic_prompt: Optional[str] = ""
    system_prompt: Optional[str] = ""
    initial_greeting: Optional[str] = ""
    booking_contact: Optional[str] = ""


@router.post("/api/business-bot/save-draft")
@router.post("/api/business-bot/admin/save-draft")
async def api_save_draft_bot(body: DeployBotRequest, admin: dict = Depends(get_current_admin)):
    """Saves or updates a draft bot configuration before public deployment."""
    admin_id = admin["id"]
    summary = body.business_summary or body.summary or f"AI Customer Assistant for {body.business_name}"
    prompt = body.dynamic_prompt or body.system_prompt or ""
    greeting = body.initial_greeting or f"Hello! Welcome to {body.business_name}. I am {body.persona_name}, your personal assistant. How can I help you today?"

    with get_db_cursor(commit=True) as cur:
        cur.execute(
            """
            INSERT INTO deployed_bots (
                bot_id, admin_id, business_name, persona_name, business_summary,
                website_url, website_data, pdf_attachments, finalized_blueprint,
                dynamic_prompt, initial_greeting, booking_contact, status, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'draft', now())
            ON CONFLICT (bot_id) DO UPDATE SET
                business_name = EXCLUDED.business_name,
                persona_name = EXCLUDED.persona_name,
                business_summary = EXCLUDED.business_summary,
                website_url = EXCLUDED.website_url,
                website_data = EXCLUDED.website_data,
                pdf_attachments = EXCLUDED.pdf_attachments,
                finalized_blueprint = EXCLUDED.finalized_blueprint,
                dynamic_prompt = EXCLUDED.dynamic_prompt,
                initial_greeting = EXCLUDED.initial_greeting,
                booking_contact = EXCLUDED.booking_contact,
                updated_at = now();
            """,
            (
                body.bot_id,
                admin_id,
                body.business_name,
                body.persona_name,
                summary,
                body.website_url,
                json.dumps(body.website_data or {}),
                json.dumps(body.pdf_attachments or []),
                json.dumps(body.finalized_blueprint or {}),
                prompt,
                greeting,
                body.booking_contact or "",
            ),
        )

    _ACTIVE_BOT_IDS_CACHE.add(body.bot_id)
    invalidate_bot_cache(body.bot_id)
    logging.info("[Save Draft Bot] Admin '%s' saved draft bot '%s' (%s)", admin["username"], body.bot_id, body.business_name)
    return {
        "success": True,
        "bot_id": body.bot_id,
        "status": "draft",
    }


@router.post("/api/business-bot/deploy")
@router.post("/api/business-bot/admin/deploy")
async def api_deploy_bot(body: DeployBotRequest, admin: dict = Depends(get_current_admin)):
    """Deploys a custom business bot, strictly binding it to the current admin with 90-day retention."""
    admin_id = admin["id"]
    summary = body.business_summary or body.summary or f"AI Customer Assistant for {body.business_name}"
    prompt = body.dynamic_prompt or body.system_prompt or ""
    greeting = body.initial_greeting or f"Hello! Welcome to {body.business_name}. I am {body.persona_name}, your personal assistant. How can I help you today?"

    with get_db_cursor(commit=True) as cur:
        cur.execute(
            """
            INSERT INTO deployed_bots (
                bot_id, admin_id, business_name, persona_name, business_summary,
                website_url, website_data, pdf_attachments, finalized_blueprint,
                dynamic_prompt, initial_greeting, booking_contact, status,
                expires_at, last_renewed_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'active', now() + INTERVAL '90 days', now(), now())
            ON CONFLICT (bot_id) DO UPDATE SET
                business_name = EXCLUDED.business_name,
                persona_name = EXCLUDED.persona_name,
                business_summary = EXCLUDED.business_summary,
                website_url = EXCLUDED.website_url,
                website_data = EXCLUDED.website_data,
                pdf_attachments = EXCLUDED.pdf_attachments,
                finalized_blueprint = EXCLUDED.finalized_blueprint,
                dynamic_prompt = EXCLUDED.dynamic_prompt,
                initial_greeting = EXCLUDED.initial_greeting,
                booking_contact = EXCLUDED.booking_contact,
                status = 'active',
                expires_at = COALESCE(deployed_bots.expires_at, now() + INTERVAL '90 days'),
                updated_at = now()
            RETURNING expires_at;
            """,
            (
                body.bot_id,
                admin_id,
                body.business_name,
                body.persona_name,
                summary,
                body.website_url,
                json.dumps(body.website_data or {}),
                json.dumps(body.pdf_attachments or []),
                json.dumps(body.finalized_blueprint or {}),
                prompt,
                greeting,
                body.booking_contact or "",
            ),
        )
        row = cur.fetchone()
        expires_at_iso = row["expires_at"].isoformat() if row and row.get("expires_at") else ""

    _ACTIVE_BOT_IDS_CACHE.add(body.bot_id)
    invalidate_bot_cache(body.bot_id)
    logging.info("[Deploy Bot] Admin '%s' deployed bot '%s' (%s) with 90-day retention", admin["username"], body.bot_id, body.business_name)
    return {
        "success": True,
        "bot_id": body.bot_id,
        "share_url": f"/bot/{body.bot_id}",
        "expires_at": expires_at_iso,
        "retention_days": 90,
    }


class UpdateBotRequest(BaseModel):
    business_name: Optional[str] = None
    persona_name: Optional[str] = None
    business_summary: Optional[str] = None
    summary: Optional[str] = None
    website_url: Optional[str] = None
    booking_contact: Optional[str] = None
    dynamic_prompt: Optional[str] = None
    system_prompt: Optional[str] = None
    initial_greeting: Optional[str] = None
    status: Optional[str] = None


@router.put("/api/business-bot/update/{bot_id}")
@router.put("/api/business-bot/admin/bots/{bot_id}")
async def api_update_bot(bot_id: str, body: UpdateBotRequest, admin: dict = Depends(get_current_admin)):
    """STRICT OWNERSHIP GUARD: Updates only if bot belongs to this specific admin."""
    admin_id = admin["id"]
    summary_val = body.business_summary or body.summary
    prompt_val = body.dynamic_prompt or body.system_prompt

    with get_db_cursor(commit=True) as cur:
        cur.execute("SELECT admin_id FROM deployed_bots WHERE bot_id = %s LIMIT 1", (bot_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Bot not found.")

        # Strict ownership validation
        if str(row["admin_id"]) != str(admin_id):
            logging.warning("Unauthorized edit attempt: Admin %s on bot %s owned by %s", admin_id, bot_id, row["admin_id"])
            raise HTTPException(status_code=403, detail="Forbidden: You can only edit bots created by your own account.")

        cur.execute(
            """
            UPDATE deployed_bots
            SET business_name = COALESCE(%s, business_name),
                persona_name = COALESCE(%s, persona_name),
                business_summary = COALESCE(%s, business_summary),
                website_url = COALESCE(%s, website_url),
                booking_contact = COALESCE(%s, booking_contact),
                dynamic_prompt = COALESCE(%s, dynamic_prompt),
                initial_greeting = COALESCE(%s, initial_greeting),
                status = COALESCE(%s, status),
                updated_at = now()
            WHERE bot_id = %s AND admin_id = %s;
            """,
            (
                body.business_name,
                body.persona_name,
                summary_val,
                body.website_url,
                body.booking_contact,
                prompt_val,
                body.initial_greeting,
                body.status,
                bot_id,
                admin_id,
            ),
        )

    if body.status:
        if body.status.lower() == "active":
            _ACTIVE_BOT_IDS_CACHE.add(bot_id)
        elif body.status.lower() == "draft":
            _ACTIVE_BOT_IDS_CACHE.discard(bot_id)
    invalidate_bot_cache(bot_id)

    logging.info("[Bot Update] Admin '%s' updated bot '%s' (status: %s)", admin["username"], bot_id, body.status)
    return {"success": True, "message": "Bot updated successfully.", "status": body.status}


@router.post("/api/business-bot/admin/bots/{bot_id}/publish")
async def api_publish_bot(bot_id: str, admin: dict = Depends(get_current_admin)):
    """STRICT OWNERSHIP GUARD: One-click publishes a draft bot to the public directory."""
    admin_id = admin["id"]
    with get_db_cursor(commit=True) as cur:
        cur.execute("SELECT admin_id FROM deployed_bots WHERE bot_id = %s LIMIT 1", (bot_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Assistant not found.")
        if str(row["admin_id"]) != str(admin_id):
            raise HTTPException(status_code=403, detail="Forbidden: You can only publish assistants created by your own account.")
        cur.execute(
            "UPDATE deployed_bots SET status = 'active', updated_at = now() WHERE bot_id = %s AND admin_id = %s;",
            (bot_id, admin_id),
        )
    _ACTIVE_BOT_IDS_CACHE.add(bot_id)
    invalidate_bot_cache(bot_id)
    logging.info("[Bot Publish] Admin '%s' published bot '%s' live to directory", admin["username"], bot_id)
    return {
        "success": True,
        "message": "Assistant published live to the public directory successfully.",
        "status": "active",
        "bot_id": bot_id,
    }


async def _async_qdrant_cleanup(col_name: str):
    """Safely and asynchronously deletes a Qdrant collection to free vector storage."""
    try:
        from qdrant_client import AsyncQdrantClient
        from src.constants import QDRANT_URL, QDRANT_API_KEY
        if QDRANT_URL:
            client = AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=10)
            await client.delete_collection(collection_name=col_name)
            await client.close()
            logging.info("[Qdrant Cleanup] Collection '%s' deleted successfully", col_name)
    except Exception as qdrant_err:
        logging.warning("[Qdrant Cleanup] Cleanup notice for '%s': %s", col_name, qdrant_err)


async def purge_expired_bots():
    """
    Automated Vector Store Maintenance:
    Finds deployed business assistants whose 90-day retention period has expired (beyond 7-day grace window),
    purges their brochure embeddings collection 'biz_{bot_id}' from Qdrant to conserve vector storage,
    and removes their database records.
    """
    try:
        expired = []
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT bot_id, business_name, expires_at
                FROM deployed_bots
                WHERE expires_at IS NOT NULL AND expires_at < (now() - INTERVAL '7 days')
                LIMIT 25;
                """
            )
            expired = cur.fetchall() or []

        for b in expired:
            bid = b["bot_id"]
            bname = b.get("business_name") or "Unknown"
            col_name = f"biz_{bid}"
            # 1. Purge Qdrant vector collection
            await _async_qdrant_cleanup(col_name)
            # 2. Cascade delete from DB
            with get_db_cursor(commit=True) as cur:
                cur.execute("DELETE FROM deployed_bots WHERE bot_id = %s;", (bid,))
            _ACTIVE_BOT_IDS_CACHE.discard(bid)
            invalidate_bot_cache(bid)
            logging.info("[Bot Purge] Automatically purged expired bot '%s' (%s) and cleaned Qdrant vector storage.", bid, bname)
    except Exception as e:
        logging.debug("[Bot Purge] Maintenance check note: %s", e)


@router.delete("/api/business-bot/admin/bots/{bot_id}")
@router.delete("/api/business-bot/delete/{bot_id}")
async def api_delete_bot(bot_id: str, admin: dict = Depends(get_current_admin)):
    """
    STRICT OWNERSHIP GUARD & RESILIENT TEARDOWN:
    Deletes the bot, associated Qdrant collection (biz_{bot_id}), and cascades
    to bot_chat_sessions, bot_messages, and bot_leads in PostgreSQL.
    """
    admin_id = admin["id"]
    with get_db_cursor(commit=False) as cur:
        cur.execute(
            "SELECT bot_id, admin_id, persona_name, business_name FROM deployed_bots WHERE bot_id = %s LIMIT 1",
            (bot_id,),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Assistant not found.")

        # Strict ownership validation
        if str(row["admin_id"]) != str(admin_id):
            logging.warning("Unauthorized delete attempt: Admin %s on bot %s owned by %s", admin_id, bot_id, row["admin_id"])
            raise HTTPException(status_code=403, detail="Forbidden: You can only delete assistants created by your own account.")

        persona_name = row["persona_name"]
        business_name = row["business_name"]

    # Step 1: Atomic PostgreSQL Deletion (foreign keys ON DELETE CASCADE automatically purge leads, chat sessions, messages)
    with get_db_cursor(commit=True) as cur:
        cur.execute(
            "DELETE FROM deployed_bots WHERE bot_id = %s AND admin_id = %s;",
            (bot_id, admin_id),
        )

    # Evict from in-memory active bot cache
    _ACTIVE_BOT_IDS_CACHE.discard(bot_id)
    invalidate_bot_cache(bot_id)

    # Step 2: Non-blocking background cleanup for Qdrant collection
    collection_name = f"biz_{bot_id}"
    asyncio.create_task(_async_qdrant_cleanup(collection_name))

    logging.info("[Bot Delete] Admin '%s' successfully deleted bot '%s' (%s - %s)", admin["username"], bot_id, persona_name, business_name)
    return {
        "success": True,
        "message": f"Assistant '{persona_name}' deleted successfully.",
        "deleted_bot_id": bot_id,
    }


@router.post("/api/business-bot/admin/bots/{bot_id}/renew")
async def api_renew_bot(bot_id: str, admin: dict = Depends(get_current_admin)):
    """STRICT OWNERSHIP GUARD: Extends assistant retention by 90 days (3 months) to keep vector embeddings active."""
    admin_id = admin["id"]
    with get_db_cursor(commit=True) as cur:
        cur.execute(
            """
            SELECT bot_id, admin_id, persona_name, business_name, expires_at,
                   (expires_at IS NOT NULL AND expires_at <= now() + INTERVAL '10 days') AS can_renew
            FROM deployed_bots
            WHERE bot_id = %s
            LIMIT 1
            """,
            (bot_id,),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Assistant not found.")
        if str(row["admin_id"]) != str(admin_id):
            raise HTTPException(status_code=403, detail="Forbidden: You can only renew assistants created by your own account.")
        if row.get("expires_at") is not None and not row.get("can_renew"):
            raise HTTPException(
                status_code=400,
                detail="Assistant can only be renewed when 10 or fewer days remain before expiration.",
            )

        cur.execute(
            """
            UPDATE deployed_bots
            SET expires_at = GREATEST(COALESCE(expires_at, now()), now()) + INTERVAL '90 days',
                last_renewed_at = now(),
                status = 'active',
                updated_at = now()
            WHERE bot_id = %s AND admin_id = %s
            RETURNING expires_at;
            """,
            (bot_id, admin_id),
        )
        updated = cur.fetchone()

    expires_at_iso = updated["expires_at"].isoformat() if updated and updated.get("expires_at") else ""
    _ACTIVE_BOT_IDS_CACHE.add(bot_id)
    invalidate_bot_cache(bot_id)
    logging.info("[Bot Renew] Admin '%s' renewed bot '%s' for 90 days (expires: %s)", admin["username"], bot_id, expires_at_iso)
    return {
        "success": True,
        "message": "Assistant retention renewed successfully for 3 months (90 days).",
        "bot_id": bot_id,
        "expires_at": expires_at_iso,
    }


@router.get("/api/business-bot/admin/bots")
async def api_get_admin_bots(admin: dict = Depends(get_current_admin)):
    """Lists ONLY the bots created by the authenticated admin."""
    admin_id = admin["id"]
    # Trigger background retention maintenance asynchronously
    asyncio.create_task(purge_expired_bots())

    with get_db_cursor(commit=False) as cur:
        cur.execute(
            """
            SELECT bot_id, business_name, persona_name, business_summary, dynamic_prompt,
                   website_url, booking_contact, status, expires_at, last_renewed_at, created_at, updated_at
            FROM deployed_bots
            WHERE admin_id = %s
            ORDER BY updated_at DESC;
            """,
            (admin_id,),
        )
        rows = cur.fetchall() or []
        return {
            "success": True,
            "bots": [
                {
                    "bot_id": r["bot_id"],
                    "business_name": r["business_name"],
                    "persona_name": r["persona_name"],
                    "business_summary": r["business_summary"],
                    "dynamic_prompt": r.get("dynamic_prompt") or "",
                    "website_url": r.get("website_url") or "",
                    "booking_contact": r.get("booking_contact") or "",
                    "status": r.get("status") or "active",
                    "expires_at": r["expires_at"].isoformat() if r.get("expires_at") else "",
                    "last_renewed_at": r["last_renewed_at"].isoformat() if r.get("last_renewed_at") else "",
                    "created_at": r["created_at"].isoformat() if r.get("created_at") else "",
                    "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else "",
                }
                for r in rows
            ],
        }


@router.get("/api/business-bot/admin/leads/{bot_id}")
async def api_get_bot_leads(bot_id: str, admin: dict = Depends(get_current_admin)):
    """STRICT OWNERSHIP GUARD: Returns leads for bot only if owned by this admin."""
    admin_id = admin["id"]
    with get_db_cursor(commit=False) as cur:
        cur.execute("SELECT admin_id FROM deployed_bots WHERE bot_id = %s LIMIT 1", (bot_id,))
        row = cur.fetchone()
        if not row or str(row["admin_id"]) != str(admin_id):
            raise HTTPException(status_code=403, detail="Forbidden: You do not have permission to view leads for this bot.")

        cur.execute(
            """
            SELECT id, customer_username, customer_name, customer_email, customer_phone,
                   inquiry_type, message_excerpt, created_at
            FROM bot_leads
            WHERE bot_id = %s
            ORDER BY created_at DESC;
            """,
            (bot_id,),
        )
        leads = cur.fetchall() or []
        formatted_leads = []
        for l in leads:
            email = (l.get("customer_email") or "").strip()
            phone = (l.get("customer_phone") or "").strip()
            contact_parts = []
            if email:
                contact_parts.append(email)
            if phone:
                contact_parts.append(phone)
            contact_str = ", ".join(contact_parts) if contact_parts else "Not provided"

            formatted_leads.append({
                "id": l["id"],
                "customer_username": l["customer_username"],
                "customer_name": (l.get("customer_name") or l["customer_username"]).strip(),
                "customer_email": email,
                "customer_phone": phone,
                "contact_info": contact_str,
                "inquiry_type": l["inquiry_type"],
                "inquiry_details": l.get("message_excerpt") or "Booking inquiry",
                "message_excerpt": l.get("message_excerpt"),
                "created_at": l["created_at"].isoformat() if l.get("created_at") else "",
            })
        return {
            "success": True,
            "leads": formatted_leads,
        }


# ═══════════════════════════════════════════════════════════════════
#  WEBSOCKET ENDPOINTS
# ═══════════════════════════════════════════════════════════════════

@router.websocket("/ws/business-bot/interview/{interview_id}")
async def ws_interview_endpoint(websocket: WebSocket, interview_id: str):
    """
    Live WebSocket connection for the Master Architect Onboarding Interview.
    Streams 8-10 turn probing sequence in raw structured JSON.
    """
    # ── Security Handshake: Authenticate admin BEFORE accept() ──
    cookie_header = websocket.headers.get("cookie", "")
    token = None
    for item in cookie_header.split(";"):
        item = item.strip()
        if item.startswith("access_token="):
            token = item.split("=", 1)[1]
            break

    if not token:
        token = websocket.query_params.get("token") or websocket.query_params.get("api_key")

    admin_user = None
    if token:
        payload = decode_access_token(token)
        if payload and payload.get("role") == "admin":
            admin_user = payload

    if not admin_user:
        logging.warning("[WS Interview] Rejecting unauthenticated WebSocket connection for %s", interview_id)
        await websocket.close(code=4401, reason="Unauthorized: Valid Admin session required")
        return

    if not await register_ws_connection(websocket):
        return

    ping_task: Optional[asyncio.Task] = None
    try:
        await websocket.accept()
        logging.info("[WS Interview] Accepted authenticated admin connection for session %s (admin: %s)", interview_id, admin_user.get("username"))
        ping_task = spawn_ws_ping_task(websocket)

        # Await initialization frame from client
        init_frame = await asyncio.wait_for(
            websocket.receive_json(),
            timeout=WS_IDLE_TIMEOUT_SECONDS,
        )
        business_name = init_frame.get("business_name", "My Business")
        persona_name = init_frame.get("persona_name", "Business Assistant")
        extracted_context = init_frame.get("extracted_context", "")

        # Create interview state machine
        interview = MasterArchitectInterview(
            business_name=business_name,
            persona_name=persona_name,
            extracted_context=extracted_context,
        )
        _active_interviews[interview_id] = interview

        # Start Turn 1
        turn_data = await interview.start()
        await websocket.send_json({
            "type": "architect_turn",
            **turn_data,
        })

        # Process turns sequentially
        while not interview.is_complete:
            data = await asyncio.wait_for(
                websocket.receive_json(),
                timeout=WS_IDLE_TIMEOUT_SECONDS,
            )
            msg_type = data.get("type", "answer")
            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if msg_type in ("finish", "complete"):
                result = await interview.finish()
                await websocket.send_json({
                    "type": "interview_complete",
                    "blueprint": result.get("finalized_blueprint", {}),
                    **result,
                })
                break

            user_answer = (data.get("content") or data.get("text") or data.get("answer") or "").strip()
            if not user_answer:
                continue

            result = await interview.step(user_answer)
            if result.get("interview_status") == "COMPLETE":
                await websocket.send_json({
                    "type": "interview_complete",
                    "blueprint": result.get("finalized_blueprint", {}),
                    **result,
                })
                break
            else:
                await websocket.send_json({
                    "type": "architect_turn",
                    **result,
                })

    except WebSocketDisconnect:
        logging.info("[WS Interview] Client disconnected: %s", interview_id)
    except asyncio.TimeoutError:
        logging.info("[WS Interview] Idle timeout (600s) reached for %s; closing connection", interview_id)
        try:
            await websocket.close(code=1000, reason="Idle session timeout")
        except Exception:
            pass
    except Exception as e:
        logging.exception("[WS Interview] Unhandled error in interview %s", interview_id)
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        if ping_task:
            ping_task.cancel()
        await unregister_ws_connection(websocket)
        _active_interviews.pop(interview_id, None)


_WARMING_BOTS: set[str] = set()
_WARMUP_SEMAPHORE = asyncio.Semaphore(2)


def _load_active_bot_cached_sync(bot_id: str) -> Optional[dict]:
    cached = get_cached_bot(bot_id)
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
            (bot_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        data = dict(row)
        set_cached_bot(bot_id, data)
        return data


async def _safe_background_warmup(chat_session: BusinessBotChatSession) -> None:
    """Safely warms bot RAG & LLM singletons in a bounded background task without blocking chat."""
    bid = chat_session.bot_id
    if bid in _WARMING_BOTS:
        return
    _WARMING_BOTS.add(bid)
    try:
        async with _WARMUP_SEMAPHORE:
            await chat_session.warm_up()
    except Exception as e:
        logging.debug("[WS Customer Chat] Non-fatal warmup note for '%s': %s", bid, e)
    finally:
        _WARMING_BOTS.discard(bid)


@router.websocket("/ws/business-bot/chat/{bot_id}")
async def ws_customer_chat_endpoint(websocket: WebSocket, bot_id: str):
    """
    Customer WebSocket Chat with deployed bot:
    Low-latency token-by-token streaming, tool status, and lead capture.
    """
    t_ws0 = time.perf_counter()
    # ── Security Handshake: Validate bot existence & active status BEFORE accept() ──
    t_status0 = time.perf_counter()
    try:
        bot_row = await asyncio.to_thread(_load_active_bot_cached_sync, bot_id)
    except Exception as e:
        logging.error("[WS Customer Chat] DB check failed for bot '%s': %s", bot_id, e)
        bot_row = None
    ws_status_ms = (time.perf_counter() - t_status0) * 1000.0

    if not bot_row or (bot_row.get("status") or "").lower() != "active":
        logging.warning("[WS Customer Chat] Rejecting connection: Bot '%s' is not active or does not exist", bot_id)
        await websocket.close(code=4404, reason="Assistant is not active or does not exist")
        return

    if not await register_ws_connection(websocket):
        return

    ping_task: Optional[asyncio.Task] = None
    warmup_task: Optional[asyncio.Task] = None
    try:
        await websocket.accept()
        logging.info("[WS Customer Chat] Accepted connection for active bot '%s'", bot_id)
        ping_task = spawn_ws_ping_task(websocket)
        # Resolve user info from cookie if present
        t_auth0 = time.perf_counter()
        cookie_header = websocket.headers.get("cookie", "")
        token = None
        for item in cookie_header.split(";"):
            item = item.strip()
            if item.startswith("access_token="):
                token = item.split("=", 1)[1]
                break

        customer_username = "Customer"
        customer_id = None
        if token:
            payload = decode_access_token(token)
            if payload:
                if payload.get("username"):
                    customer_username = payload["username"]
                if payload.get("sub"):
                    try:
                        customer_id = uuid.UUID(str(payload["sub"]))
                    except Exception:
                        customer_id = None
        ws_auth_ms = (time.perf_counter() - t_auth0) * 1000.0

        # Check for existing session within 72 hours (3-day inactivity window)
        t_sess0 = time.perf_counter()
        active_session = None
        session_expired = False
        if customer_id or (customer_username and customer_username != "Customer"):
            def _sync_lookup_session():
                with get_db_cursor(commit=False) as cur:
                    if customer_id:
                        cur.execute(
                            """
                            SELECT session_id, updated_at,
                                   (updated_at >= now() - INTERVAL '72 hours') AS is_active
                            FROM bot_chat_sessions
                            WHERE bot_id = %s AND customer_id = %s
                            ORDER BY updated_at DESC
                            LIMIT 1;
                            """,
                            (bot_id, str(customer_id)),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT session_id, updated_at,
                                   (updated_at >= now() - INTERVAL '72 hours') AS is_active
                            FROM bot_chat_sessions
                            WHERE bot_id = %s AND customer_name = %s
                            ORDER BY updated_at DESC
                            LIMIT 1;
                            """,
                            (bot_id, customer_username),
                        )
                    return cur.fetchone()

            try:
                latest_session = await asyncio.to_thread(_sync_lookup_session)
                if latest_session:
                    if latest_session.get("is_active"):
                        active_session = latest_session
                    else:
                        session_expired = True
                        logging.info(
                            "[WS Customer Chat] Session %s for user '%s' expired (>72h inactivity)",
                            latest_session.get("session_id"),
                            customer_username,
                        )
            except Exception as e:
                logging.warning("[WS Customer Chat] Session lookup error: %s", e)
        ws_sess_ms = (time.perf_counter() - t_sess0) * 1000.0

        ws_hist_ms = 0.0
        if active_session:
            session_id = active_session["session_id"]
            chat_session = BusinessBotChatSession(
                bot_id=bot_id,
                session_id=session_id,
                customer_username=customer_username,
                customer_id=str(customer_id) if customer_id else None,
                bot_data=bot_row,
            )
            t_whist0 = time.perf_counter()
            raw_history = []
            def _sync_fetch_messages():
                with get_db_cursor(commit=False) as cur:
                    cur.execute(
                        """
                        SELECT role, content
                        FROM bot_messages
                        WHERE session_id = %s
                        ORDER BY id ASC;
                        """,
                        (session_id,),
                    )
                    return cur.fetchall() or []

            try:
                raw_history = await asyncio.to_thread(_sync_fetch_messages)
            except Exception as e:
                logging.warning("[WS Customer Chat] Could not fetch previous messages: %s", e)
            ws_hist_ms = (time.perf_counter() - t_whist0) * 1000.0

            logging.info(
                "[WS Customer Chat] Resumed session %s with %d messages for user '%s'",
                session_id,
                len(raw_history),
                customer_username,
            )
            await websocket.send_json({
                "type": "resumed_history",
                "session_id": session_id,
                "resumed": True,
                "messages": [
                    {"role": r["role"], "content": r["content"]}
                    for r in raw_history
                ],
                "persona_name": chat_session.bot_data.get("persona_name"),
                "business_name": chat_session.bot_data.get("business_name"),
            })
        else:
            session_id = f"bcs_{uuid.uuid4().hex[:10]}"
            chat_session = BusinessBotChatSession(
                bot_id=bot_id,
                session_id=session_id,
                customer_username=customer_username,
                customer_id=str(customer_id) if customer_id else None,
                bot_data=bot_row,
            )
            greeting = await chat_session.get_greeting()
            logging.info(
                "[WS Customer Chat] Started fresh session %s for user '%s'",
                session_id,
                customer_username,
            )
            await websocket.send_json({
                "type": "greeting",
                "session_id": session_id,
                "resumed": False,
                "session_expired": session_expired,
                "content": greeting,
                "persona_name": chat_session.bot_data.get("persona_name"),
                "business_name": chat_session.bot_data.get("business_name"),
            })

        # Safe non-blocking background warmup while user reads greeting/types Turn 1
        warmup_task = asyncio.create_task(_safe_background_warmup(chat_session))

        log_perf_kv(
            "ws_connect",
            bot_id=bot_id,
            session_id=session_id,
            resumed=1 if active_session else 0,
            status_ms=round(ws_status_ms, 1),
            auth_ms=round(ws_auth_ms, 1),
            sess_ms=round(ws_sess_ms, 1),
            bot_load_ms=round(getattr(chat_session, "_bot_load_ms", 0.0), 1),
            hist_ms=round(ws_hist_ms, 1),
            total_ws_setup_ms=round((time.perf_counter() - t_ws0) * 1000.0, 1),
        )

        while True:
            frame = await asyncio.wait_for(
                websocket.receive_json(),
                timeout=WS_IDLE_TIMEOUT_SECONDS,
            )
            frame_type = frame.get("type", "user_message")

            if frame_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if frame_type in ("user_message", "query"):
                user_msg = (frame.get("content") or frame.get("query") or frame.get("text") or "").strip()
                if not user_msg:
                    continue

                async for chunk_event in chat_session.stream_reply(user_msg):
                    await websocket.send_json(chunk_event)

    except WebSocketDisconnect:
        logging.info("[WS Customer Chat] Client disconnected from bot %s", bot_id)
    except asyncio.TimeoutError:
        logging.info("[WS Customer Chat] Idle timeout (600s) reached for bot %s; closing connection", bot_id)
        try:
            await websocket.close(code=1000, reason="Idle session timeout")
        except Exception:
            pass
    except Exception as e:
        logging.exception("[WS Customer Chat] Error in bot %s", bot_id)
        try:
            await websocket.send_json({"type": "error", "message": "An error occurred during chat session."})
        except Exception:
            pass
    finally:
        if ping_task:
            ping_task.cancel()
        await unregister_ws_connection(websocket)
