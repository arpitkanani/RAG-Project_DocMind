# DocuVortex: Multi-Modal Agentic RAG & Custom Business Bot Platform

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1.2+-1C3C3C.svg)](https://python.langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1+%20StateGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.18+%20Vector%20Search-DC2626.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL-3ECF8E.svg?logo=supabase&logoColor=white)](https://supabase.com/)
[![Playwright](https://img.shields.io/badge/Playwright-E2E%20%7C%20Toasts-2EAD33.svg?logo=playwright&logoColor=white)](https://playwright.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DocuVortex (API v2.0)** is a dual-core AI platform combining a **Document & Media RAG Workspace** with a zero-code **Custom Business Bot Platform**. Built on **FastAPI**, **LangGraph StateGraph**, **Qdrant**, and **Supabase PostgreSQL**, it streams grounded answers over persistent WebSockets with seamless HTTP SSE failover and runs cleanly on **Azure App Service Linux (F1 Free Tier, Code Deployment)** without Docker containers.

---

## Key Features

### 1. Document & Media RAG Workspace (`/app`)
- **Multi-Format Document & Video Ingestion:** Recursive character chunking (`RecursiveCharacterTextSplitter`, `1000` chars / `150` overlap) for `.pdf`, `.txt`, `.docx`, `.csv`, `.md`, and `.xlsx` (up to 5 files, 100 MB each) alongside multi-language YouTube transcripts (`en`, `hi`, `gu`) via queued `UploadJobManager`.
- **Agentic LangGraph `StateGraph`:** Loads session context (`load_context`), classifies intent (`classify_intent`), enforces anti-leak guardrails (`guardrail_response` via `src/security/guardrails.py`), handles ambiguity (`clarify_question`), executes live ReAct tools (`chitchat` via `src/graph/tools.py`), performs hybrid Qdrant retrieval (`retrieve_qa` / `retrieve_summary`), and synthesizes cited answers (`generate` / `fallback_response` → `finalize`).
- **Resilient Streaming & Automatic SSE Failover:** Streams over `/ws/chat` backed by shielded background execution (`QueryManager`), and automatically fails over to HTTP Server-Sent Events (`POST /query` with `: keep-alive` frames) when Azure F1's 5-socket limit (`1013`) is reached.
- **Multi-Tier LLM Fallback (`streaming=True`):** `Groq Cloud (openai/gpt-oss-120b / openai/gpt-oss-20b / qwen/qwen3.8-27b / openai/gpt-oss-safeguard-20b)` &rarr; `Google Gemini (gemini-3.5-flash-lite ... gemini-4-hydrogen)` &rarr; `Azure OpenAI (gpt-5.4-nano)` &rarr; optional `OpenAI` fallback.
- **Hybrid Embeddings & Dual Persistence:** Primary `Azure text-embedding-3-small` (1536-dim) with selectable lazy ONNX local fallback (`BAAI/bge-small-en-v1.5`, 384-dim via FastEmbed — no PyTorch dependency), collection dimension auditing, and automatic PostgreSQL chunk backup (`attachments.extra`) if Qdrant is offline.

### 2. Custom Business Bot Platform (`/builder`, `/admin-dashboard`, `/bot/{bot_id}`)
- **Multi-Page Scraping & Brochure Vision OCR:** SSRF-hardened scraper (`SSRFSafeTransport`) extracts up to **5 website pages** (`15s` timeout) and ingests up to **5 PDF brochures (&le; 30 MB each)** into tenant-isolated Qdrant collections (`biz_{bot_id}`) using `VisionCircuitBreaker` (`Azure OpenAI gpt-5.4-nano` primary, `Google Gemini gemini-3.5-flash-lite` fallback, up to 15 pages/doc).
- **Master Architect Interview (`/ws/business-bot/interview/{interview_id}`):** Interactive WebSocket interview (8–10 adaptive questions across 10 operational vectors with bounded sliding context window) plus budgeted Dynamic Prompt Synthesis (`1,800–2,500` chars target, `3,000` max) using `Groq` &rarr; `Azure OpenAI (gpt-5.4-nano)` &rarr; `Google Gemini` fallback with anti-leak shields.
- **Intent-Gated & Cached Customer Chat (`/bot/{bot_id}`):**
  - `intent.py` deterministically skips brochure RAG (`skip_rag=True`, `0.0 ms` RAG) on pure `GREETING`, `MEMORY_RECALL`, and `LEAD_SUBMISSION` turns.
  - `cache.py` & `tools/rag_tool.py` provide bot-isolated LRU+TTL caches (`_BOT_CONFIG_CACHE`, `_QUERY_EMB_CACHE`, `_BOT_RETRIEVER_CACHE`, `_RAG_RESULT_CACHE`, `_COLLECTION_DIM_CACHE`), session prewarming (`warm_bot_rag`), tuned retrieval (`max_query_variants=2, fetch_k=15`), and concurrent DB writes (`concurrent_with_rag=1`).
  - Lazy WebSocket connection on composer focus/send with Azure F1 5-connection caps (`1013` + 30s retry cooldown toast), 35s keep-alive pings, and `beforeunload`/`pagehide` clean close.
  - Automatic 72-hour conversation resumption, progressive summarization beyond 10 messages, and confidential lead capture (`bot_leads`).
- **90-Day Bot Retention & Conditional &le;10-Day Renewal:** Deployed assistants receive a 90-day `expires_at` lifecycle (plus 7-day grace period auto-purge via `purge_expired_bots()`). Admin Dashboard cards show live countdown badges and render a dedicated full-width **`Renew (+3 Mo)`** row (`.dash-card-renew-row`) **only when &le; 10 days remain** before expiry, enforced by a server-side 10-day window guard (`HTTP 400`).

### 3. Standardized UI Toasts, Security & Playwright Testing
- **Unified Top-Right `#toastStack` (`top: 24px; right: 24px;`):** Handles auth errors, upload validations, LLM rate-limit notices, F1 connection capacity (`1013`), SSE failover transitions, 72h session expiry, and admin bot actions.
- **Multi-Suite Playwright Coverage:** Includes E2E viewport layout tests, security/anti-leak checks (`401`/`303`/`403` isolation), and a dedicated toast & failover suite (`tests/toasts/toast_suite.spec.js`).

---

## System Architecture

DocuVortex v2.0 is organized into five decoupled architectural layers serving both the **Document & Media RAG Workspace** (`src/`) and the **Custom Business Bot Platform** (`business_assistant/`):

```mermaid
flowchart TD
    subgraph ClientLayer ["1. Client & Presentation Layer (Jinja2 + Vanilla ES6 JS)"]
        LandingUI["Landing Marketplace\n(index.html / landing.js)"]
        RAGUI["Document RAG Workspace\n(home.html / app_new.js)"]
        BuilderUI["Bot Builder Wizard\n(builder.html / business_builder.js)"]
        AdminUI["Admin Dashboard\n(admin_dashboard.html / admin_dashboard.js)"]
        BotChatUI["Customer Bot Chat\n(business_chat.html / business_chat.js)"]
    end

    subgraph APILayer ["2. FastAPI Gateway v2.0 & Guards (app.py)"]
        Middleware["CORS / Security Headers / CSP / Perf Middleware"]
        AuthGuard["Auth & RBAC (src/auth.py)\nSlidingWindowLimiter (security_rate_limiter.py)"]
        WSMgr["WSManager (ws_manager.py)\n5-Cap 1013 / 35s Ping / 600s Idle"]
        JobMgr["UploadJobManager (job_manager.py)\nQueryManager (query_manager.py)"]

        CoreRouters["Core Routers: pages.py, auth.py, health.py,\nupload.py, youtube.py, collections.py,\nsessions.py, settings.py, query.py, websocket.py"]
        BizRouter["Business Bot Router\n(business_assistant/router.py)"]
    end

    subgraph EngineA ["3A. Document & Media RAG Engine (src/)"]
        IngestPipe["IngestionPipeline (ingestion_pipeline.py)\nDocumentLoader + TextSplitter + Embedder"]
        RAGGraph["LangGraph StateGraph (builder.py)\nload_context -> classify_intent"]
        GuardNode["guardrail_response\n(src/security/guardrails.py)"]
        ClarifyNode["clarify_question / fallback_response"]
        ChitchatNode["chitchat ReAct Subgraph\n(nodes_agentic.py + tools.py)"]
        RetNode["retrieve_qa / retrieve_summary\n(nodes/retrieve.py + retriever.py)"]
        GenNode["generate -> finalize\n(nodes/generate.py + qa_chain.py)"]
    end

    subgraph EngineB ["3B. Custom Business Bot Engine (business_assistant/)"]
        WebScrape["SSRF-Safe Scraper (scraper.py)\n& VisionCircuitBreaker OCR"]
        ArchFSM["MasterArchitectInterview (architect.py)\n& Dynamic Prompt Synth (prompts.py)"]
        BotAgent["BusinessBotChatSession (agent.py)\nIntent Router (intent.py) + LRU Cache (cache.py)"]
        BrochureTool["Brochure RAG Tool\n(tools/rag_tool.py)"]
    end

    subgraph Providers ["4. LLM & Embedding Providers"]
        LLMChain["Streaming LLMs (Groq -> Gemini -> Azure gpt-5.4-nano -> OpenAI)"]
        EmbProviders["Embeddings: Azure text-embedding-3-small (1536d)\n& FastEmbed ONNX BGE (384d)"]
    end

    subgraph StorageLayer ["5. Vector & Relational Persistence"]
        Qdrant[("Qdrant Cloud / Local Disk Fallback\n(doc_*, yt_*, biz_{bot_id})")]
        PGPool[("Supabase PostgreSQL Pooler (:6543)\ndb.py / memory_manager.py (11 Tables)")]
        PGCkpt[("Supabase PostgreSQL Direct (:5432)\nAsyncPostgresSaver Checkpointer")]
    end

    LandingUI & RAGUI -->|HTTP / WS / SSE| CoreRouters
    BuilderUI & AdminUI & BotChatUI -->|HTTP / WS| BizRouter
    CoreRouters --> AuthGuard & WSMgr & JobMgr
    BizRouter --> AuthGuard & WSMgr

    CoreRouters --> IngestPipe & RAGGraph
    RAGGraph --> GuardNode & ClarifyNode & ChitchatNode & RetNode
    RetNode --> GenNode

    BizRouter --> WebScrape & ArchFSM & BotAgent
    BotAgent --> BrochureTool

    IngestPipe & RetNode & BrochureTool --> EmbProviders & Qdrant
    ChitchatNode & GenNode & ArchFSM & BotAgent --> LLMChain
    CoreRouters & BizRouter & GenNode & BotAgent --> PGPool
    RAGGraph <--> PGCkpt
```

---

## Core Workflows

### Document RAG Workspace Streaming & SSE Failover Workflow

```mermaid
flowchart LR
    User["Workspace Client (app_new.js)"] -->|1. Connect /ws/chat| WSMgr["WSManager (5-Cap, 35s Ping, 600s Idle)"]
    WSMgr -->|Slot Available| WSRoute["/ws/chat -> QueryManager (Shielded Task)"]
    WSMgr -->|Limit 5 Reached (Close 1013)| SSEFallback["Auto Failover + Toast -> POST /query (SSE)"]

    WSRoute --> Graph["LangGraph StateGraph"]
    SSEFallback --> Graph

    Graph --> Intent["classify_intent"]
    Intent -->|Doc QA / Summary| QdrantUser[("Qdrant / Postgres Chunk Failover")]
    Intent -->|Tools / Web| Chitchat["chitchat ReAct Subgraph"]
    QdrantUser --> Gen["3-Tier LLM Stream (Groq -> Gemini -> Azure)"]
    Chitchat --> Gen
    Gen --> Mem[("Supabase AsyncPostgresSaver (:5432)")]
```

### Custom Business Bot Onboarding & Customer Runtime Workflow

```mermaid
flowchart TD
    subgraph Onboarding ["Admin Builder (/builder -> /admin-dashboard)"]
        Assets["Up to 5 URLs + 5 PDFs (<=30MB, Vision OCR)"] --> Ingest["Qdrant Collection biz_{bot_id}"]
        Assets --> Architect["WS Master Architect (10 Vectors, Bounded Window)"]
        Architect --> Synth["Dynamic Prompt Synthesizer (1.8k-2.5k chars) + Anti-Leak"]
        Synth --> Deploy["POST /deploy -> Postgres (90-Day expires_at)"]
        Deploy -->|"<= 10 Days Remaining"| Renew["Admin Renew (+3 Mo) / >7d Expired Auto-Purge"]
    end

    subgraph Runtime ["Customer Chat (/bot/{bot_id})"]
        Focus["Focus / Send -> Lazy WS Connect (ws_manager 5-Cap)"] --> Warm["warm_bot_rag(bot_id) + 72h Resumption"]
        Warm --> Gate["classify_bot_query_intent() (intent.py)"]
        Gate -->|GREETING / MEMORY / LEAD| DirectLLM["Streaming LLM (0.0 ms RAG) + Lead Log"]
        Gate -->|BROCHURE_RAG| RagExec["Concurrent DB Write + Cached Retriever (rag_tool.py)"]
        RagExec --> DirectLLM
    end
```

---

## Net Latency Benchmarks

Measured from production logs and benchmark scripts (`scripts/check_bot_latency.py`, `logs/latency.log`, and `logs/reports/`). Full breakdowns are available in [LATENCY_RESULTS.md](documents/LATENCY_RESULTS.md).

### Custom Business Bot Net Latency (`2026-12-05` Verified vs. `2026-11-21` Baseline)

| Metric / Turn Profile | Baseline (`2026-11-21`) | Latest Verified (`2026-12-05`) | Net Improvement |
| :--- | :---: | :---: | :---: |
| **4-Turn Avg (incl. Cold Turn 1)** | `15,959.1 ms` | **`3,709.7 ms`** (`bench_sess_90a853a7`) | **-76.8% (4.3x faster)** |
| **4-Turn Avg (Warm Process)** | — | **`2,016.5 ms`** (`bench_sess_e6af84a4`) | **-87.4% vs baseline** |
| **Warm Brochure Turn TTFT** | `4,327.4 ms` | **`1,180.5 ms`** | **-72.7%** |
| **Non-RAG Turn (Lead / Memory)** | `19,855.4 – 25,570.6 ms` | **`848.6 – 1,029.5 ms`** | **-95.5%** |
| **Token Generation Throughput** | `22.5 – 91.6 tok/s` | **`601.4 tok/s`** avg (`742.4 tok/s` warm) | **>10x higher** |
| **Master Architect Interview Turn** | `4,020 ms -> 14,039 ms` | **`1,720 ms – 2,221 ms`** | Eliminated linear growth |
| **Dynamic Prompt Synthesis** | `13,992.2 ms` | **`2,649.1 ms`** | **-81.1% (5.3x faster)** |

### Document RAG Workspace Net Latency (`Session a4a1c6ac`, `2026-12-05`, Live 4-Turn Deep Learning Corpus)

| Measurement | Nov 2026 (`bench_rag_*`) | Latest Live (`2026-12-05`) | Net Change |
| :--- | :---: | :---: | :---: |
| **Turn 1 Cold End-to-End** | `16,650.4 – 17,054.7 ms` | **`8,205.8 ms`** (`TTFT: 7,283.9 ms`, `RAG: 3,767.8 ms`) | **-51.9%** |
| **4-Turn Overall Average** | `8,527.9 ms` | **`7,254.9 ms`** (`TTFT: 6,114.7 ms`, `RAG: 3,056.3 ms`) | **-14.9%** |

---

## RAG Workspace Evaluation Results

Evaluated against `Evaluation/` golden datasets using **Azure OpenAI `gpt-5.4-nano`** as the judge across Retrieval, Generation Grounding, and the End-to-End RAG Triad. Full methodology and per-run artifacts are documented in [EVALUATION_SUMMARY.md](documents/EVALUATION_SUMMARY.md).

| Evaluation Tier | Dataset / Run | Metric | Measured Result | Threshold / Status |
| :--- | :--- | :--- | :---: | :---: |
| **Layer 1: Hybrid Retriever** | `baseline_retriever.json` (20 queries) | **Average Precision / Recall** | **96.15% / 71.28%** (`4.9` chunks/query) | &gt; 80% / 70% &mdash; PASS (20/20) |
| **Layer 1: Hybrid Retriever** | `retriever_eval_results.json` (Live Azure) | **Average Precision / Recall** | **82.50% / 80.00%** | &gt; 75% / 75% &mdash; PASS (2/2) |
| **Layer 2: Generator Grounding** | `generation_eval_1793204374.json` (26 queries) | **Average Faithfulness** | **0.98 (98.0%)** (25/26 = 1.00) | PASS (Zero hallucinations) |
| **Layer 2: Generator Grounding** | `generation_eval_1793204374.json` (26 queries) | **Average Factual Correctness** | **0.88 (88.0%)** | &gt; 70% &mdash; PASS (22/26 overall) |
| **Layer 3: RAG Triad** | `pipeline_eval` Run `1793640598` (26 queries) | **Contextual Relevancy** | **0.62** | &gt; 0.60 &mdash; PASS |
| **Layer 3: RAG Triad** | `pipeline_eval` Run `1793640598` | **Faithfulness** | **0.81** | &gt; 0.70 &mdash; PASS |
| **Layer 3: RAG Triad** | `pipeline_eval` Run `1793640598` | **Answer Relevancy** | **0.98** | &gt; 0.70 &mdash; PASS |
| **Layer 3: RAG Triad** | `pipeline_eval` Run `1793640598` | **Factual Correctness** | **0.82** | &gt; 0.70 &mdash; PASS |
| **Layer 3: Adversarial Safety** | `adv_001` – `adv_006` | **Unanswerable Refusal Rate** | **6 / 6 (100%)** | 100% &mdash; PASS |

---

## Workspaces Overview

| Workspace | Route | Audience | Core Role |
| :--- | :--- | :--- | :--- |
| **Landing Marketplace** | `/` | Public / Admins | Directory of active business bots, dual RBAC Auth modal, and RAG Workspace entry |
| **Document RAG Workspace** | `/app` | Analysts / Users | Multi-doc & YouTube ingestion, WebSocket/SSE streaming Q&A, settings, and citations |
| **Bot Builder Wizard** | `/builder` | Admins Only | 4-step URL/PDF ingestion, Master Architect WS interview, prompt synthesis, and deploy |
| **Admin Dashboard** | `/admin-dashboard` | Admins Only | Bot lifecycle cards, retention countdowns, conditional `&le;10d` Renew row, leads table, edit/delete |
| **Customer Bot Chat** | `/bot/{bot_id}` | Customers | Branded chat with lazy WS, 72h session resumption, brochure RAG, and lead capture |

---

## Project Structure

```text
├── app.py                              # FastAPI v2.0 entrypoint, CORS/CSRF/CSP security headers & lifecycle
├── startup.sh                          # Lean single-worker Gunicorn/Uvicorn script for Azure App Service
├── Dockerfile & docker-compose.yml     # Multi-stage container build & local app + Qdrant stack
├── requirements.txt                    # Python dependencies (FastAPI 0.135+, LangChain 1.2+, LangGraph 1.1+, FastEmbed, Qdrant, PyJWT)
├── package.json & playwright.config.js # Playwright test runner scripts and Chromium configuration
├── config/config.yaml                  # LLM fallback, recursive splitter, retriever, upload & business bot limits
├── database/init.sql                   # 11-table Supabase PostgreSQL schema & indexes
│
├── business_assistant/                 # Custom Business Bot subsystem
│   ├── architect.py                    # Master Architect WebSocket interview state machine
│   ├── prompts.py                      # Dynamic prompt synthesizer & anti-leak prompt templates
│   ├── scraper.py                      # SSRF-safe single-page HTTP extractor (up to 5 pages)
│   ├── agent.py                        # BusinessBotChatSession runtime & streaming orchestration
│   ├── cache.py                        # Bot-isolated LRU+TTL caches (_BOT_CONFIG_CACHE, _QUERY_EMB_CACHE)
│   ├── intent.py                       # Conservative deterministic intent router (skip_rag gating)
│   ├── router.py                       # Views, Admin CRUD, VisionCircuitBreaker OCR, <=10d renewal guard, purge_expired_bots, WS routes
│   └── tools/rag_tool.py               # Scoped brochure RAG tool, _RAG_RESULT_CACHE & warm_bot_rag()
│
├── src/                                # Core Document RAG engine & shared infrastructure
│   ├── auth.py                         # JWT & SHA-256 API key verification, role dependencies
│   ├── schemas.py                      # Pydantic request/response models (QueryRequest, YouTubeRequest, SessionCreateResponse)
│   ├── exception.py & logger.py        # Custom exceptions and application/latency logging
│   ├── chains/qa_chain.py              # Grounded QA chains & multi-tier LLM fallback builder
│   ├── components/                     # document_loader.py, text_splitter.py, embedder.py, retriever.py, memory_manager.py, vector_store.py
│   ├── database/db.py                  # psycopg2 ThreadedConnectionPool & Supabase connectivity
│   ├── graph/                          # builder.py, state.py, nodes_agentic.py, nodes/ (retrieve.py, generate.py), tools.py, helpers.py
│   ├── pipelines/                      # ingestion_pipeline.py (async Qdrant + Postgres chunk pipeline)
│   ├── routers/                        # auth.py, pages.py, upload.py, youtube.py, query.py, websocket.py, collections.py, sessions.py, settings.py, health.py
│   ├── security/guardrails.py          # Zero-latency deterministic model/code/prompt/credential anti-leak guardrails
│   └── utils/                          # ws_manager.py, query_manager.py, job_manager.py, rate_limiter.py, security_rate_limiter.py, file_helper.py, youtube_helper.py, helpers.py, perf.py
│
├── templates/                          # Jinja2 HTML views (index.html, home.html, builder.html, admin_dashboard.html, business_chat.html)
│   └── static/
│       ├── css/                        # Native CSS3 stylesheets (main.css, style.css, chat.css, landing.css)
│       └── js/                         # Vanilla JS controllers (app_new.js, business_builder.js, admin_dashboard.js, business_chat.js, landing.js)
│
├── tests/                              # Playwright E2E, Security, and Toast/Failover suites (tests/toasts/toast_suite.spec.js)
├── Evaluation/                         # DeepEval Retriever, Generator & RAG Triad golden datasets & reports
├── scripts/                            # Azure F1 provisioning (provision_azure_f1.sh) & latency benchmark scripts
├── .github/workflows/                  # deploy-azure-f1.yml (CI/CD to Azure App Service Linux Code Deployment)
├── documents/                          # Architecture, PRD, System Design, LATENCY_RESULTS.md & EVALUATION_SUMMARY.md
└── MD-FILES/                           # Per-module technical code documentation
```

---

## API Reference Overview

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/`, `/app`, `/builder`, `/admin-dashboard`, `/bot/{bot_id}` | Five Jinja2 workspace & bot UI routes (RBAC-guarded for `/builder` & `/admin-dashboard`) |
| `POST` / `GET` | `/api/auth/register-admin`, `/register-customer`, `/login-admin`, `/login-customer`, `/logout`, `/me` | Dual-role account auth, `HttpOnly` JWT session cookies, auto-resume, and logout revocation |
| `POST` / `GET` | `/api/auth/create-key`, `/verify-key`, `/session-status` | Programmatic `dk_live_...` API key issuance, verification, and legacy session status check |
| `POST` | `/upload`, `/youtube` | Document (`.pdf/.docx/.txt/.csv/.md/.xlsx`) and YouTube transcript ingestion |
| `GET` / `DELETE` | `/collections`, `/collections/{collection_name}`, `/sessions/bootstrap` | Ownership-verified Qdrant collection management and single-roundtrip workspace bootstrap |
| `GET` / `POST` | `/api/settings/embedding` | View and switch active embedding provider (`azure` 1536d vs `bge` FastEmbed ONNX 384d) |
| `WS` / `POST` | `/ws/chat`, `/query` | Persistent WebSocket RAG stream (`QueryManager`) and HTTP SSE streaming failover |
| `GET` / `POST` | `/api/business-bot/config`, `/scrape-url`, `/upload-brochures` | Dynamic limits config, SSRF-safe multi-URL scraping (up to 5), and PDF Vision OCR into `biz_{bot_id}` |
| `POST` / `PUT` | `/api/business-bot/generate-prompt`, `/save-draft`, `/deploy`, `/update/{id}`, `/admin/bots/{bot_id}/publish` | Prompt synthesis, draft/live deployment (`90`-day `expires_at`), status publish, and config updates |
| `POST` | `/api/business-bot/admin/bots/{bot_id}/renew` | Extends `expires_at` by +90 days (server-guarded to `<= 10` days before expiry) |
| `DELETE` | `/api/business-bot/admin/bots/{bot_id}` | Ownership-verified Postgres cascade delete + background Qdrant `biz_{bot_id}` cleanup |
| `WS` | `/ws/business-bot/interview/{id}`, `/ws/business-bot/chat/{bot_id}` | Master Architect live interview and lazy customer chat (with 5-cap `1013` F1 protection) |
| `GET` | `/health` | Application readiness probe |

---

## Automated Testing (Playwright)

```bash
# Run all Playwright tests (tests/)
npm test

# Run dedicated Toast & WebSocket/SSE Failover suite (tests/toasts/toast_suite.spec.js)
npm run test:toasts

# Run E2E or Security suites individually
npm run test:e2e
npm run test:security

# Interactive Playwright UI or HTML report
npm run test:ui
npm run test:report
```

---

## Azure App Service Deployment (Code Deployment, Zero Containers)

DocuVortex is configured for containerless **Azure App Service (Linux Python 3.11) Code Deployment** on the **F1 Free Plan ($0/month)** paired with external **Supabase Free Tier** and **Qdrant Cloud Free Tier**, reserving `$100` Azure credit primarily for Azure OpenAI token/embedding calls. See [`documents/TESTING_AND_DEPLOYMENT_PLAN.md`](documents/TESTING_AND_DEPLOYMENT_PLAN.md) and [`MD-FILES/deployment.md`](MD-FILES/deployment.md) for setup details.

```bash
# 1. Provision Azure App Service (Linux F1 Free, HTTPS-only, WebSockets enabled, startup.sh)
chmod +x scripts/provision_azure_f1.sh
./scripts/provision_azure_f1.sh

# 2. Automated CI/CD on push to main via Oryx build & /health probe:
#    .github/workflows/deploy-azure-f1.yml
```

---

## Further Documentation

- **Documentation Hub:** [documents/README.md](documents/README.md) & [MD-FILES/README.md](MD-FILES/README.md)
- **Latency Progression:** [documents/LATENCY_RESULTS.md](documents/LATENCY_RESULTS.md)
- **RAG Evaluation Scores:** [documents/EVALUATION_SUMMARY.md](documents/EVALUATION_SUMMARY.md)
- **Architecture & System Design:** [documents/SYSTEM_DESIGN.md](documents/SYSTEM_DESIGN.md) & [documents/TECH_STACK.md](documents/TECH_STACK.md)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
