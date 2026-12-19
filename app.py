import asyncio
import os
import sys
import warnings

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

warnings.filterwarnings("ignore", category=UserWarning, module=r"langgraph.*")
warnings.filterwarnings("ignore", message=r".*allowed_objects.*")

from contextlib import asynccontextmanager
from dotenv import load_dotenv
load_dotenv()

# Clean and guarantee LangSmith tracing environment configuration
for _k in [
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_ENDPOINT",
]:
    _v = os.getenv(_k)
    if _v:
        os.environ[_k] = _v.strip().strip('"').strip("'")

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGSMITH_TRACING"] = "true"

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.components.embedder import Embedder
from src.database.db import get_db_cursor, init_db, test_connection, prewarm_pool
from src.logger import logging
from src.utils.perf import init_perf_context, finish_perf_context, is_perf_enabled
from src.routers.auth import router as auth_router
from src.routers.collections import router as collections_router
from src.routers.health import router as health_router
from src.routers.pages import router as pages_router
from src.routers.query import router as query_router
from src.routers.sessions import router as sessions_router
from src.routers.settings import router as settings_router
from src.routers.upload import router as upload_router
from src.routers.websocket import router as websocket_router
from src.routers.youtube import router as youtube_router
from business_assistant.router import router as business_assistant_router

from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import psycopg
from psycopg import generators
if getattr(generators, "_connect", None):
    # Fix psycopg-binary 3.3.8 Cython C-extension signature mismatch on Windows where
    # connect() takes only (conninfo) and rejects timeout=timeout keyword argument.
    generators.connect = generators._connect
import yaml


def _get_checkpointer_conn_uri() -> str:
    """
    Direct connection (port 5432) — REQUIRED for LangGraph checkpointer.
    PgBouncer transaction pooler (port 6543) does not support prepared statements,
    so the checkpointer must connect directly to PostgreSQL on port 5432.
    """
    db_uri = os.getenv("CHECKPOINTER_DATABASE_URL") or os.getenv("LANGGRAPH_DATABASE_URL")
    if db_uri:
        if db_uri.startswith("postgres://"):
            db_uri = db_uri.replace("postgres://", "postgresql://", 1)
        if "sslmode=" not in db_uri and ("supabase.com" in db_uri or "supabase.co" in db_uri):
            sep = "&" if "?" in db_uri else "?"
            db_uri = f"{db_uri}{sep}sslmode=require"
        if "keepalives=" not in db_uri:
            sep = "&" if "?" in db_uri else "?"
            db_uri = f"{db_uri}{sep}keepalives=1&keepalives_idle=30&keepalives_interval=10&keepalives_count=5"
        return db_uri

    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f).get("postgres", {})

    host = os.getenv("POSTGRES_HOST", str(cfg.get("host", "localhost")))
    port = os.getenv("POSTGRES_PORT", str(cfg.get("port", 5432)))
    user = os.getenv("POSTGRES_USER", str(cfg.get("user", "docmind")))
    password = os.getenv("POSTGRES_PASSWORD", str(cfg.get("password", "docmind123")))
    dbname = os.getenv("POSTGRES_DB", str(cfg.get("database", "docmind")))
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"


async def _run_data_retention_cleanup():
    """Wipes chat, uploaded document records, and demo bots after inactivity window."""
    while True:
        try:
            # Sleep 24 hours between cleanups
            await asyncio.sleep(86400)
            from src.components.memory_manager import MemoryManager
            from src.database.db import get_db_cursor
            with get_db_cursor(commit=False) as cur:
                cur.execute("SELECT id FROM users WHERE is_active = true")
                users = cur.fetchall()
            for u in users:
                await MemoryManager.aprune_expired_sessions(user_id=str(u["id"]))

            # Clean up demo bots older than 30 days and purge their Qdrant collections
            try:
                with get_db_cursor(commit=True) as cur:
                    cur.execute("SELECT bot_id FROM deployed_bots WHERE created_at < (now() - interval '30 days');")
                    expired_bots = [r["bot_id"] for r in cur.fetchall()]
                    if expired_bots:
                        cur.execute("DELETE FROM deployed_bots WHERE bot_id = ANY(%s);", (expired_bots,))
                        from src.components.vector_store import VectorStore
                        vs = VectorStore()
                        for b_id in expired_bots:
                            try:
                                vs.client.delete_collection(f"biz_{b_id}")
                            except Exception:
                                pass
                        logging.info("Cleaned up %d expired 30-day demo bot(s) and collections.", len(expired_bots))
            except Exception as bot_clean_err:
                logging.debug("Bot 30-day retention cleanup note: %s", bot_clean_err)

        except asyncio.CancelledError:
            break
        except Exception as e:
            logging.error("Data retention background cleanup task failed: %s", e)
            await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # -1. Startup Security Validation: Ensure critical environment variables exist and are secure
    is_prod = os.getenv("ENV", "dev").lower() not in ("dev", "development")
    sec_key = (os.getenv("SECRET_KEY") or "").strip()
    if is_prod:
        if not sec_key or len(sec_key) < 32 or "docuvortex_fallback" in sec_key:
            raise RuntimeError(
                "FATAL: Insecure or missing SECRET_KEY in production. Must be at least 32 characters long."
            )
    elif not sec_key:
        logging.warning("⚠️ SECRET_KEY not configured in .env; falling back to local development key.")

    # 0. Clean up any leftover temporary session files in root (*.ses, :memory:.ses, etc.)
    try:
        for fname in os.listdir("."):
            if fname.endswith(".ses") or ("memory" in fname and ".ses" in fname):
                try:
                    os.remove(fname)
                    logging.info("Cleaned up orphaned temporary file: %s", fname)
                except Exception as e:
                    logging.warning("Could not remove orphaned file %s: %s", fname, e)
    except Exception as e:
        logging.warning("Error checking orphaned session files: %s", e)

    # Diagnostic: Scan recent logs and validate app_new.js syntax
    try:
        import subprocess, shutil
        log_files = [f for f in os.listdir("logs") if f.endswith(".log") and f not in ("latest.log", "latest_scan.log")]
        if log_files:
            log_files.sort(key=lambda x: os.path.getmtime(os.path.join("logs", x)), reverse=True)
            shutil.copyfile(os.path.join("logs", log_files[0]), "logs/latest_scan.log")
            logging.info("Copied most recent log %s to logs/latest_scan.log", log_files[0])
        if not is_prod:
            try:
                for js_f in ["templates/static/js/app_new.js", "templates/static/js/landing.js"]:
                    res = subprocess.run(["node", "-c", js_f], capture_output=True, text=True)
                    if res.returncode != 0:
                        logging.error("❌ JS SYNTAX ERROR in %s:\n%s", js_f, res.stderr)
                    else:
                        logging.info("✅ %s syntax check passed cleanly.", js_f)
            except Exception as e:
                logging.info("Node syntax validator note: %s", e)
    except Exception as e:
        logging.warning("Diagnostic check note: %s", e)

    # 1. Test app connection pool & initialize tables
    try:
        init_db()
        test_connection()
        prewarm_pool(2)
    except Exception as e:
        logging.error("Could not auto-initialize DB tables: %s", e)

    # Warm up Embedder and VectorStore client singletons
    try:
        from src.components.embedder import Embedder
        from src.components.vector_store import VectorStore
        Embedder()
        VectorStore()
    except Exception as e:
        logging.warning("Model and vector store warmup note: %s", e)

    # LangSmith observability confirmation
    if os.getenv("LANGCHAIN_TRACING_V2") == "true" or os.getenv("LANGSMITH_TRACING") == "true":
        ls_project = os.getenv("LANGCHAIN_PROJECT") or os.getenv("LANGSMITH_PROJECT") or "DocuVortex-Prod"
        logging.info("✅ LangSmith Tracing active & connected | Project: %s", ls_project)
    else:
        logging.warning("⚠️ LangSmith Tracing is inactive")

    # 2. Setup PostgreSQL Checkpointer Pool on Supabase direct connection (port 5432)
    db_uri = _get_checkpointer_conn_uri()
    logging.info("Initializing LangGraph checkpointer connection to Supabase...")

    # Start data retention background worker (7 days retention)
    cleanup_task = asyncio.create_task(_run_data_retention_cleanup())

    try:
        async with AsyncConnectionPool(
            conninfo=db_uri,
            min_size=0,
            max_size=5,
            max_idle=60.0,
            max_lifetime=300.0,
            reconnect_timeout=15.0,
            check=AsyncConnectionPool.check_connection,
            kwargs={
                "autocommit": True,
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 5,
            },
        ) as pool:
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()
            app.state.checkpointer = checkpointer
            from src.graph.builder import build_rag_graph
            app.state.rag_graph = build_rag_graph(checkpointer=checkpointer)
            logging.info("✅ Supabase LangGraph checkpointer (port 5432) ready & attached to StateGraph")
            yield
    except Exception as e:
        logging.error("❌ Failed to initialize AsyncPostgresSaver checkpointer pool: %s", e)
        app.state.checkpointer = None
        from src.graph.builder import build_rag_graph
        app.state.rag_graph = build_rag_graph(checkpointer=None)
        yield
    finally:
        cleanup_task.cancel()
        try:
            from src.components.vector_store import close_async_client
            await close_async_client()
        except Exception as e:
            logging.debug("VectorStore async client shutdown note: %s", e)
        logging.info("DocuVortex API shut down.")


app = FastAPI(
    title="DocuVortex API",
    description="AI Document Intelligence System",
    version="2.0",
    lifespan=lifespan,
)

# ─── Strict Fail-Safe CORS Configuration ───────────────────────────────────────
env_mode = os.getenv("ENV", "dev").lower().strip()
is_dev = env_mode in ("dev", "development")
cors_origins_raw = os.getenv("CORS_ORIGINS", "").strip()

if not cors_origins_raw or cors_origins_raw == "*":
    if not is_dev:
        raise RuntimeError(
            "FATAL: In production (ENV!=dev), CORS_ORIGINS must be explicitly configured "
            "with trusted domain(s). Wildcard '*' is strictly prohibited when credentials are true."
        )
    cors_origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
    logging.info("CORS initialized in DEV mode with localhost origins: %s", cors_origins)
else:
    cors_origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()]
    if "*" in cors_origins and not is_dev:
        raise RuntimeError(
            "FATAL: Wildcard '*' in CORS_ORIGINS is prohibited in production when allow_credentials=True."
        )
    logging.info("CORS initialized with configured origins: %s", cors_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    """Enforces essential HTTP security headers and CSP in Report-Only mode."""
    try:
        response = await call_next(request)
    except asyncio.CancelledError:
        raise
    except Exception:
        raise

    # 1. Clickjacking defense
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    # 2. MIME sniffing defense
    response.headers["X-Content-Type-Options"] = "nosniff"
    # 3. Referrer Policy
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    # 4. Permissions Policy
    response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"

    # 5. CSP in Report-Only mode first (monitors violations without breaking UI)
    csp_report_only = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: https:; "
        "connect-src 'self' ws: wss:; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "report-uri /api/csp/report"
    )
    response.headers["Content-Security-Policy-Report-Only"] = csp_report_only

    # 6. HSTS in production
    is_dev_mode = os.getenv("ENV", "dev").lower() in ("dev", "development")
    if not is_dev_mode:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains; preload"

    return response


@app.middleware("http")
async def perf_timing_middleware(request: Request, call_next):
    """Measures request execution breakdown when PERF_DEBUG=1 and adds Server-Timing header."""
    if not is_perf_enabled():
        return await call_next(request)
    init_perf_context(request.method, request.url.path)
    response = None
    try:
        response = await call_next(request)
        return response
    finally:
        _, server_timing = finish_perf_context()
        if server_timing and response is not None:
            response.headers["Server-Timing"] = server_timing


@app.middleware("http")
async def no_cache_static_middleware(request: Request, call_next):
    """Ensures static assets and HTML templates are never cached with 304 in development."""
    try:
        response = await call_next(request)
    except asyncio.CancelledError:
        # Gracefully handle client disconnect or server shutdown cancellation
        raise
    except Exception:
        raise

    if request.url.path in ("/", "/app", "/home", "/landing", "/admin-dashboard", "/builder"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    elif request.url.path.startswith("/static/"):
        is_dev = os.getenv("ENV", "dev").lower() in ("dev", "development")
        if is_dev:
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        else:
            response.headers["Cache-Control"] = "public, max-age=300, stale-while-revalidate=60"
    return response


@app.post("/api/csp/report", include_in_schema=False)
async def csp_report_endpoint(request: Request):
    """Captures and logs CSP violation reports during report-only monitoring."""
    try:
        body = await request.body()
        if len(body) > 16384:
            return {"status": "ignored_too_large"}
        import json
        report = json.loads(body.decode("utf-8", errors="ignore"))
        logging.warning("[CSP VIOLATION REPORT] %s", report)
    except Exception as e:
        logging.debug("CSP report ingestion note: %s", e)
    return {"status": "ok"}


@app.post("/api/telemetry/log", include_in_schema=False)
async def log_client_telemetry(request: Request):
    """Captures frontend JavaScript errors, unhandled rejections, and milestone pings."""
    try:
        raw = await request.body()
        if len(raw) > 16384:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=413, content={"status": "ignored_too_large", "error": "Telemetry payload exceeds 16KB limit"})
        import json
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        log_type = str(data.get("type", "info")).lower()
        msg = data.get("message") or data.get("msg") or str(data)
        file_info = f" [{data.get('file', 'client')}:{data.get('line', '?')}:{data.get('col', '?')}]" if data.get("line") else ""
        stack = f"\n    Stack: {data.get('stack')}" if data.get("stack") else ""
        if log_type in ("error", "exception", "unhandledrejection"):
            logging.error("🔴 [CLIENT ERROR] %s%s%s", msg, file_info, stack)
        elif log_type == "warn":
            logging.warning("🟡 [CLIENT WARN] %s%s", msg, file_info)
        else:
            logging.debug("📱 [CLIENT LOG] %s%s", msg, file_info)
    except Exception as e:
        logging.warning("📱 [CLIENT LOG RAW] err: %s", e)
    return {"status": "ok"}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Sanitizes unhandled 500 exceptions in production to prevent internal path leaks."""
    import uuid
    from fastapi.responses import JSONResponse
    req_id = uuid.uuid4().hex[:8]
    logging.exception("[REQUEST_ERROR:%s] Unhandled exception on %s %s: %s", req_id, request.method, request.url.path, exc)
    is_dev = os.getenv("ENV", "dev").lower() in ("dev", "development")
    if is_dev:
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "code": "internal_server_error", "request_id": req_id},
        )
    return JSONResponse(
        status_code=500,
        content={"error": "An internal server error occurred. Please try again.", "code": "server_error", "request_id": req_id},
    )


static_dir = "templates/static" if os.path.exists("templates/static") else "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Register modular routers
app.include_router(auth_router)
app.include_router(health_router)
app.include_router(pages_router)
app.include_router(query_router)
app.include_router(upload_router)
app.include_router(youtube_router)
app.include_router(collections_router)
app.include_router(sessions_router)
app.include_router(settings_router)
app.include_router(websocket_router)
app.include_router(business_assistant_router)
