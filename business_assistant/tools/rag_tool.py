import time
from typing import Optional
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

from src.components.retriever import Retriever
from src.exception import CollectionNotFoundError, KnowledgeBaseEmptyError
from src.logger import logging, log_latency
from src.utils.perf import capture_rag_perf, log_perf_kv, mask_pii

_RAG_RESULT_CACHE: dict[tuple[str, str], tuple[float, str]] = {}
_BOT_RETRIEVER_CACHE: dict[str, Retriever] = {}
RAG_CACHE_TTL_SEC = 120.0


def invalidate_bot_rag_cache(bot_id: Optional[str] = None) -> None:
    """Evicts brochure RAG cached answers and cached Retriever instances for `bot_id`."""
    if bot_id:
        for k in list(_RAG_RESULT_CACHE.keys()):
            if k[0] == bot_id:
                _RAG_RESULT_CACHE.pop(k, None)
        _BOT_RETRIEVER_CACHE.pop(bot_id, None)
        try:
            from src.components.retriever import invalidate_cached_db
            invalidate_cached_db(f"biz_{bot_id}")
        except Exception:
            pass
    else:
        _RAG_RESULT_CACHE.clear()
        _BOT_RETRIEVER_CACHE.clear()


def _get_or_create_retriever(bot_id: str, collection_name: str) -> Retriever:
    retriever = _BOT_RETRIEVER_CACHE.get(bot_id)
    if retriever is None:
        # Tuned Business Bot retrieval profile (benchmarked 90-100% Top-5 overlap vs v=3, fk=25)
        retriever = Retriever(
            collection_names=[collection_name],
            max_query_variants=2,
            fetch_k=15,
        )
        _BOT_RETRIEVER_CACHE[bot_id] = retriever
    return retriever


async def warm_bot_rag(bot_id: str) -> None:
    """Safely prewarms Retriever, Embedder, AsyncQdrantClient HTTP/2 connection, and metadata caches."""
    collection_name = f"biz_{bot_id}"
    try:
        import asyncio
        retriever = await asyncio.to_thread(_get_or_create_retriever, bot_id, collection_name)
        await retriever._resolve_target_collections()
        await asyncio.to_thread(retriever._get_cached_db, collection_name)
        if retriever.vs.is_remote:
            ac = retriever.vs._async_client()
            await ac.get_collections()
    except Exception as e:
        logging.debug("[Brochure RAG Warmup] Non-fatal warmup note for bot '%s': %s", bot_id, e)


def get_brochure_rag_tool(bot_id: str):
    """
    Creates an LLM-callable RAG tool bound to the specific deployed bot's
    brochures vector collection (biz_{bot_id}).
    Reuses existing Retriever from src.components.retriever without modifying core RAG code.
    Instruments vector search with @traceable, granular sub-step telemetry, and PII masking.
    """
    collection_name = f"biz_{bot_id}"

    @tool
    @traceable(name="BrochureRAG.search", run_type="retriever")
    async def search_business_brochures(query: str, config: RunnableConfig = None) -> str:
        """Search the business brochures, product manuals, and catalogs for verified facts, pricing, usage instructions, and benefits.

        Args:
            query: The specific question or topic to search for in the brochures.
        """
        masked_q = mask_pii(query)
        cfg_dict = config.get("configurable", {}) if isinstance(config, dict) else {}
        trace_id = cfg_dict.get("trace_id", "")
        rag_stats_sink = cfg_dict.get("rag_stats_sink")

        cache_key = (bot_id, " ".join(query.strip().lower().split()))
        cached_entry = _RAG_RESULT_CACHE.get(cache_key)
        if cached_entry and (time.time() - cached_entry[0]) < RAG_CACHE_TTL_SEC:
            logging.info("[Brochure RAG Tool] Serving cached context (<1ms) for %r", masked_q[:60])
            if isinstance(rag_stats_sink, dict):
                rag_stats_sink.update({"rag_cache_hit": 1, "emb_ms": 0.0, "qdrant_ms": 0.0, "total_rag_ms": 0.1})
            log_perf_kv(
                "rag",
                trace_id=trace_id or "-",
                bot=bot_id,
                query_masked=masked_q,
                rag_cache_hit=1,
                total_rag_ms=0.1,
            )
            return cached_entry[1]

        logging.info("[Brochure RAG Tool] Query: %r | Collection: %s", masked_q, collection_name)
        with capture_rag_perf(trace_id=trace_id) as rag_perf:
            t_rag_start = time.perf_counter()
            try:
                t_init0 = time.perf_counter()
                retriever = _get_or_create_retriever(bot_id, collection_name)
                init_ms = (time.perf_counter() - t_init0) * 1000.0
                rag_perf["qdrant_client_init_ms"] = round(init_ms, 1)

                ranked_docs = await retriever.retrieve_ranked(query)
                rag_duration_ms = (time.perf_counter() - t_rag_start) * 1000.0
                rag_perf["total_rag_ms"] = round(rag_duration_ms, 1)

                t_merge0 = time.perf_counter()
                if not ranked_docs:
                    res_text = "No matching information found in the uploaded brochures."
                else:
                    excerpts = []
                    for doc, score, col in ranked_docs[:5]:
                        content = doc.page_content.strip()
                        page = doc.metadata.get("page", "unknown")
                        source = doc.metadata.get("source", "brochure.pdf")
                        excerpts.append(f"[{source}, Page {page}]:\n{content}")
                    res_text = "\n\n---\n\n".join(excerpts)
                merge_ms = (time.perf_counter() - t_merge0) * 1000.0
                rag_perf["merge_and_format_ms"] = round(merge_ms, 1)
                _RAG_RESULT_CACHE[cache_key] = (time.time(), res_text)

                if isinstance(rag_stats_sink, dict):
                    emb_total = round(sum(rag_perf.get("emb_ms", [])), 1)
                    qdrant_wall = round(max(rag_perf.get("qdrant_ms", []) or [0.0]), 1)
                    rag_stats_sink.update({
                        "rag_cache_hit": 0,
                        "emb_cache_hit": rag_perf.get("emb_cache_hit", 0),
                        "init_ms": rag_perf.get("qdrant_client_init_ms", 0.0),
                        "exists_check_ms": rag_perf.get("collection_exists_check_ms", 0.0),
                        "dim_check_ms": rag_perf.get("dim_check_ms", 0.0),
                        "emb_ms": emb_total,
                        "qdrant_ms": qdrant_wall,
                        "rerank_ms": rag_perf.get("rerank_ms", 0.0),
                        "total_rag_ms": round(rag_duration_ms, 1),
                        "variant_count": rag_perf.get("variant_count", 0),
                        "candidate_count": rag_perf.get("candidate_count", 0),
                        "final_count": rag_perf.get("final_count", 0),
                    })

                log_latency(
                    "BROCHURE_RAG",
                    f"Trace: {trace_id or '-'} | Bot: '{bot_id}' | Collection: '{collection_name}' | Query: {masked_q[:80]!r} | "
                    f"Retrieved: {len(ranked_docs) if ranked_docs else 0} chunks | Init: {init_ms:.1f}ms | Latency: {rag_duration_ms:.1f}ms",
                )

                log_perf_kv(
                    "rag",
                    trace_id=trace_id or "-",
                    bot=bot_id,
                    query_masked=masked_q,
                    init_ms=rag_perf.get("qdrant_client_init_ms", 0.0),
                    exists_check_ms=rag_perf.get("collection_exists_check_ms", 0.0),
                    dim_check_ms=rag_perf.get("dim_check_ms", 0.0),
                    variants_build_ms=rag_perf.get("query_variants_build_ms", 0.0),
                    variants=rag_perf.get("variant_count", 0),
                    candidates=rag_perf.get("candidate_count", 0),
                    final=rag_perf.get("final_count", 0),
                    emb_calls=rag_perf.get("emb_calls", 0),
                    emb_ms_each=rag_perf.get("emb_ms", []),
                    emb_provider=rag_perf.get("emb_provider", "unknown"),
                    emb_model=rag_perf.get("emb_model", "unknown"),
                    emb_batched=rag_perf.get("emb_batched", 0),
                    emb_cache_hit=rag_perf.get("emb_cache_hit", 0),
                    qdrant_calls=rag_perf.get("qdrant_calls", 0),
                    qdrant_ms_each=rag_perf.get("qdrant_ms", []),
                    rerank_ms=rag_perf.get("rerank_ms", 0.0),
                    merge_and_format_ms=round(merge_ms, 1),
                    rag_cache_hit=0,
                    total_rag_ms=round(rag_duration_ms, 1),
                    cold=rag_perf.get("cold", 0),
                )

                return res_text

            except (CollectionNotFoundError, KnowledgeBaseEmptyError) as e:
                rag_duration_ms = (time.perf_counter() - t_rag_start) * 1000.0
                if isinstance(rag_stats_sink, dict):
                    rag_stats_sink.update({"total_rag_ms": round(rag_duration_ms, 1), "error": str(e)[:60]})
                log_latency("BROCHURE_RAG", f"Trace: {trace_id or '-'} | Bot: '{bot_id}' | Collection not found/empty in {rag_duration_ms:.1f}ms: {e}")
                log_perf_kv(
                    "rag",
                    trace_id=trace_id or "-",
                    bot=bot_id,
                    query_masked=masked_q,
                    exists_check_ms=rag_perf.get("collection_exists_check_ms", 0.0),
                    total_rag_ms=round(rag_duration_ms, 1),
                    error=str(e)[:60],
                    cold=rag_perf.get("cold", 0),
                )
                logging.warning("[Brochure RAG Tool] Collection not found or empty: %s", e)
                return "No brochures available for this business."
            except Exception as e:
                rag_duration_ms = (time.perf_counter() - t_rag_start) * 1000.0
                if isinstance(rag_stats_sink, dict):
                    rag_stats_sink.update({"total_rag_ms": round(rag_duration_ms, 1), "error": str(e)[:60]})
                log_latency("BROCHURE_RAG", f"Trace: {trace_id or '-'} | Bot: '{bot_id}' | Retrieval error in {rag_duration_ms:.1f}ms: {e}")
                log_perf_kv(
                    "rag",
                    trace_id=trace_id or "-",
                    bot=bot_id,
                    query_masked=masked_q,
                    exists_check_ms=rag_perf.get("collection_exists_check_ms", 0.0),
                    total_rag_ms=round(rag_duration_ms, 1),
                    error=str(e)[:60],
                    cold=rag_perf.get("cold", 0),
                )
                err_str = str(e).lower()
                logging.warning("[Brochure RAG Tool] Retrieval fallback triggered: %s", e)

                # High-Availability Failover: Fetch verified brochure/website text directly from PostgreSQL
                try:
                    with get_db_cursor(commit=False) as cur:
                        cur.execute(
                            "SELECT business_summary, website_data, pdf_attachments FROM deployed_bots WHERE bot_id = %s LIMIT 1;",
                            (bot_id,),
                        )
                        b_row = cur.fetchone()
                    if b_row:
                        summary_txt = (b_row.get("business_summary") or "").strip()
                        if summary_txt:
                            logging.info("⚡ [Brochure RAG Tool] Direct Context Injection active from PostgreSQL backup for bot '%s'", bot_id)
                            return f"[HIGH-AVAILABILITY VERIFIED BACKUP CONTEXT]:\n{summary_txt}\n\n(Answer the customer inquiry accurately based on this verified content)."
                except Exception as fb_e:
                    logging.warning("[Brochure RAG Tool] Direct context fetch note: %s", fb_e)

                return "Note: Real-time brochure lookup is temporarily unavailable; please answer based on the verified business blueprint and core policies."

    return search_business_brochures
