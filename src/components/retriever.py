import asyncio
from collections import Counter
import re
import sys
import time
from typing import List, Tuple, Optional, Any, Dict

import httpx
import yaml
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_qdrant import QdrantVectorStore
from langsmith import traceable
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as rest

from src.components.vector_store import VectorStore
from src.exception import (
    CollectionEmbeddingMismatchError,
    CollectionNotFoundError,
    CustomException,
    KnowledgeBaseEmptyError,
    VectorStoreUnavailableError,
)
from src.logger import logging

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)

_qdrant_db_cache: dict[str, QdrantVectorStore] = {}
_COLLECTION_EXISTS_CACHE: dict[str, float] = {}
COLLECTION_CACHE_TTL_SEC = 600.0


def invalidate_cached_db(collection_name: str):
    _qdrant_db_cache.pop(collection_name, None)
    _COLLECTION_EXISTS_CACHE.pop(collection_name, None)


STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves", "give", "tell", "explain", "describe", "define"
}


class Retriever:
    """Handles single-collection and multi-collection retrieval with async search."""

    def __init__(
        self,
        collection_names: List[str] | None = None,
        max_query_variants: Optional[int] = None,
        fetch_k: Optional[int] = None,
    ):
        try:
            self.explicit_scope = collection_names is not None
            self.collection_names = [name for name in (collection_names or []) if name]
            self.vs = VectorStore(
                collection_name=self.collection_names[0] if self.collection_names else None
            )
            self.search_type = config["retriever"]["search_type"]
            self.k = config["retriever"]["k"]
            self.fetch_k = fetch_k if fetch_k is not None else config["retriever"].get("fetch_k", self.k)
            self.lambda_mult = config["retriever"].get("lambda_mult", 0.5)
            self.score_threshold = config["retriever"]["score_threshold"]
            self.collection_margin = config["retriever"].get("collection_margin", 0.78)
            self.doc_margin = config["retriever"].get("doc_margin", 0.55)
            self.max_query_variants = max_query_variants if max_query_variants is not None else config["retriever"].get("max_query_variants", 2)
        except Exception as e:
            raise CustomException(e, sys)

    def retrieve(self, query: str) -> List[Document]:
        return asyncio.run(self.aretrieve(query))

    async def aretrieve(self, query: str) -> List[Document]:
        ranked_docs = await self.retrieve_ranked(query)
        return [doc for doc, _, _ in ranked_docs]

    @traceable(run_type="retriever", name="retrieve_ranked")
    async def retrieve_ranked(self, query: str, config: RunnableConfig = None) -> List[Tuple[Document, float, float]]:
        """Retrieve the best chunks with final rank and semantic confidence asynchronously."""
        try:
            logging.info("Async Retrieving for: %s...", query[:50])
            t_check0 = time.perf_counter()
            target_collections = await self._resolve_target_collections()
            coll_check_ms = (time.perf_counter() - t_check0) * 1000.0

            if not target_collections:
                logging.info("retrieve_ranked: no target collections to search (session has no documents)")
                try:
                    from src.utils.perf import get_rag_perf
                    perf_col = get_rag_perf()
                    if perf_col:
                        perf_col["collection_exists_check_ms"] = round(coll_check_ms, 1)
                except Exception:
                    pass
                return []

            t_var0 = time.perf_counter()
            query_variants = self._build_query_variants(query)
            var_build_ms = (time.perf_counter() - t_var0) * 1000.0

            tasks = [
                self._search_collection(coll, query, query_variants)
                for coll in target_collections
            ]
            results = await asyncio.gather(*tasks)

            collected_docs: List[Tuple[Document, float]] = []
            for doc_list in results:
                collected_docs.extend(doc_list)

            t_rerank0 = time.perf_counter()
            ranked_docs = self._rerank_documents(query, collected_docs)
            rerank_ms = (time.perf_counter() - t_rerank0) * 1000.0

            try:
                from src.utils.perf import get_rag_perf, record_rag_counts
                perf_col = get_rag_perf()
                if perf_col:
                    perf_col["collection_exists_check_ms"] = round(coll_check_ms, 1)
                    perf_col["query_variants_build_ms"] = round(var_build_ms, 1)
                    perf_col["rerank_ms"] = round(rerank_ms, 1)
                    record_rag_counts(len(query_variants), len(collected_docs), len(ranked_docs))
            except Exception:
                pass

            filtered = [
                item for item in ranked_docs
                if item[2] >= self.score_threshold or item[1] >= 12.0
            ]

            if filtered:
                best_by_collection: dict[str, float] = {}
                for doc, final_score, _ in filtered:
                    coll = doc.metadata.get("collection_name")
                    if coll not in best_by_collection or final_score > best_by_collection[coll]:
                        best_by_collection[coll] = final_score

                top_score = max(best_by_collection.values())
                competitive_collections = {
                    coll for coll, score in best_by_collection.items()
                    if score >= top_score * self.collection_margin
                }

                collection_filtered = [
                    item for item in filtered
                    if item[0].metadata.get("collection_name") in competitive_collections
                ]

                docs = []
                for coll in competitive_collections:
                    coll_docs = sorted(
                        [item for item in collection_filtered if item[0].metadata.get("collection_name") == coll],
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    if not coll_docs:
                        continue
                    coll_best = coll_docs[0][1]
                    docs.extend(
                        item for item in coll_docs
                        if item[1] >= coll_best * self.doc_margin or item[2] >= 0.48
                    )

                docs = sorted(docs, key=lambda item: item[1], reverse=True)[: self.k]
            else:
                docs = []

            if not docs and ranked_docs:
                best_doc, best_final_score, best_semantic_score = ranked_docs[0]
                if best_semantic_score >= max(self.score_threshold - 0.05, 0.35) or best_final_score >= 10.0:
                    best_collection = best_doc.metadata.get("collection_name")
                    same_collection_docs = [
                        item for item in ranked_docs
                        if item[0].metadata.get("collection_name") == best_collection
                    ]
                    docs = same_collection_docs[: min(self.k, 3)]

            logging.info(
                "Retrieved %d grounded chunks across %d collections",
                len(docs),
                len(target_collections),
            )
            return docs
        except (CollectionNotFoundError, KnowledgeBaseEmptyError, CollectionEmbeddingMismatchError):
            raise
        except (VectorStoreUnavailableError, Exception) as e:
            err_str = str(e).lower()
            if any(k in err_str for k in ("connection", "connect", "timeout", "offline", "unreachable", "6333", "refused", "unavailable")):
                logging.warning("⚡ Primary vector store unreachable (%s). Initiating autonomous PostgreSQL failover...", e)
                return await self._fallback_retrieve_from_postgres(query, target_collections or self.collection_names)
            raise CustomException(e, sys)

    async def _fallback_retrieve_from_postgres(
        self, query: str, target_collections: List[str]
    ) -> List[Tuple[Document, float, float]]:
        """Autonomous failover: loads pre-saved chunks from PostgreSQL attachments when Qdrant is offline."""
        try:
            from src.database.db import get_db_cursor
            logging.info("⚡ Activating autonomous PostgreSQL backup retrieval for %s", target_collections)
            all_chunks = []
            with get_db_cursor(commit=False) as cur:
                cur.execute(
                    "SELECT name, collection, extra FROM attachments WHERE collection = ANY(%s);",
                    (target_collections or self.collection_names,),
                )
                rows = cur.fetchall()
                for row in rows:
                    extra = row.get("extra") or {}
                    chunks_list = extra.get("chunks", []) if isinstance(extra, dict) else []
                    for c in chunks_list:
                        all_chunks.append(
                            Document(
                                page_content=c.get("content", ""),
                                metadata={
                                    "source": row.get("name", "document"),
                                    "collection_name": row.get("collection", "default"),
                                    **c.get("metadata", {}),
                                },
                            )
                        )

            if not all_chunks:
                logging.warning("No pre-saved chunks found in PostgreSQL attachments for failover.")
                return []

            # Rerank against query using lexical scoring
            ranked = self._rerank_documents(query, [(d, 0.75) for d in all_chunks])
            logging.info("⚡ Autonomous failover successfully retrieved %d grounded chunks from PostgreSQL", len(ranked[:self.k]))
            return ranked[:self.k]
        except Exception as fb_err:
            logging.warning("Autonomous PostgreSQL fallback retrieval note: %s", fb_err)
            return []

    async def _resolve_target_collections(self) -> List[str]:
        now = time.time()
        # If caller explicitly provided collection_names (even if empty):
        if self.explicit_scope:
            if not self.collection_names:
                # No collections attached to this session -> return empty immediately without global leak
                return []

            # Fast path: check in-memory collection existence cache (saves 500-800ms Qdrant network call)
            try:
                from src.utils.helpers import _collections_cache
                known_available = _collections_cache.get("data", [])
                for name in self.collection_names:
                    if name in known_available:
                        _COLLECTION_EXISTS_CACHE[name] = now
            except Exception:
                pass

            all_cached = all(
                (now - _COLLECTION_EXISTS_CACHE.get(name, 0.0)) < COLLECTION_CACHE_TTL_SEC
                for name in self.collection_names
            )
            if all_cached:
                return self.collection_names

            try:
                available = await self.vs.alist_collections()
                for coll in available:
                    _COLLECTION_EXISTS_CACHE[coll] = now

                missing = [name for name in self.collection_names if name not in available]
                if missing:
                    # Defensive: check if attachments exist in postgres
                    from src.database.db import get_db_cursor
                    with get_db_cursor(commit=False) as cur:
                        cur.execute("SELECT collection FROM attachments WHERE collection = ANY(%s);", (missing,))
                        db_found = [r["collection"] for r in cur.fetchall()]
                    really_missing = [m for m in missing if m not in db_found]
                    if really_missing:
                        raise CollectionNotFoundError(really_missing)
                return self.collection_names
            except CollectionNotFoundError:
                raise
            except Exception as e:
                logging.warning("Could not contact remote Qdrant to list collections (%s); trusting session scope for failover", e)
                return self.collection_names

        # Unscoped / global fallback (e.g. CLI tools or background workers)
        try:
            available = await self.vs.alist_collections()
            for coll in available:
                _COLLECTION_EXISTS_CACHE[coll] = now
            if not available:
                raise KnowledgeBaseEmptyError(
                    "No documents found. Please upload a document first."
                )
            return available
        except KnowledgeBaseEmptyError:
            raise
        except Exception as e:
            logging.warning("Global collection list failed (%s)", e)
            return []

    async def _search_collection(
        self,
        collection_name: str,
        query: str,
        query_variants: List[str],
    ) -> List[Tuple[Document, float]]:
        try:
            db = self._get_cached_db(collection_name)
        except CollectionEmbeddingMismatchError:
            raise
        except Exception as e:
            err_str = str(e).lower()
            if "vector dimension" in err_str or "dimension error" in err_str or "wrong input" in err_str or "dim:" in err_str:
                actual_dim = self.vs.get_collection_vector_dimension(collection_name) or (384 if self.vs.active_specs["dimension"] == 1536 else 1536)
                actual_model = "BAAI/bge-small-en-v1.5" if actual_dim == 384 else "text-embedding-3-small"
                raise CollectionEmbeddingMismatchError(
                    collection_name=collection_name,
                    expected_model=self.vs.active_specs["model"],
                    actual_model=actual_model,
                    expected_dim=self.vs.active_specs["dimension"],
                    actual_dim=actual_dim,
                )
            raise

        # Fix 2: Query embedding cache + single batched native async embedding for missed variants
        variant_vectors = None
        if self.search_type != "mmr":
            try:
                from business_assistant.cache import get_cached_query_embedding, set_cached_query_embedding
            except Exception:
                get_cached_query_embedding = None
                set_cached_query_embedding = None

            try:
                t_emb0 = time.perf_counter()
                emb_provider = self.vs.embedder.provider
                emb_model_name = self.vs.active_specs["model"]
                cached_vecs: List[Optional[List[float]]] = []
                missed_indices: List[int] = []
                missed_texts: List[str] = []

                for idx, v_text in enumerate(query_variants):
                    c_vec = get_cached_query_embedding(emb_provider, emb_model_name, v_text) if get_cached_query_embedding else None
                    cached_vecs.append(c_vec)
                    if c_vec is None:
                        missed_indices.append(idx)
                        missed_texts.append(v_text)

                if missed_texts:
                    new_vecs = await self.vs.embedding_model.aembed_documents(missed_texts)
                    for idx, vec in zip(missed_indices, new_vecs):
                        cached_vecs[idx] = vec
                        if set_cached_query_embedding:
                            set_cached_query_embedding(emb_provider, emb_model_name, query_variants[idx], vec)

                if all(v is not None for v in cached_vecs):
                    variant_vectors = cached_vecs  # type: ignore
                emb_dur = (time.perf_counter() - t_emb0) * 1000.0
                try:
                    from src.utils.perf import get_rag_perf
                    rp = get_rag_perf()
                    if rp:
                        rp["emb_calls"] = 1 if missed_texts else 0
                        rp["emb_batched"] = 1 if len(missed_texts) > 1 else 0
                        rp["emb_provider"] = emb_provider
                        rp["emb_model"] = emb_model_name
                        rp["emb_cache_hit"] = 1 if not missed_texts else 0
                        rp["emb_ms"] = [round(emb_dur, 1)]
                except Exception:
                    pass
            except Exception as emb_err:
                logging.warning("Batched embedding failed, falling back to sequential: %s", emb_err)
                variant_vectors = None

        # Fast-path: single batched native AsyncQdrantClient.query_batch_points over HTTP/2
        if self.search_type != "mmr" and self.vs.is_remote and variant_vectors and len(variant_vectors) == len(query_variants):
            t_q0 = time.perf_counter()
            try:
                ac = self.vs._async_client()
                batch_reqs = [
                    rest.QueryRequest(query=vec, limit=self.fetch_k, with_payload=True)
                    for vec in variant_vectors
                ]
                batch_responses = await ac.query_batch_points(collection_name=collection_name, requests=batch_reqs)
                q_dur_ms = (time.perf_counter() - t_q0) * 1000.0
                try:
                    from src.utils.perf import record_rag_qdrant
                    record_rag_qdrant(q_dur_ms)
                except Exception:
                    pass

                docs: List[Tuple[Document, float]] = []
                for resp in batch_responses:
                    for point in (getattr(resp, "points", None) or []):
                        payload = point.payload or {}
                        text = payload.get("page_content", "")
                        if not text:
                            continue
                        meta = dict(payload.get("metadata") or {})
                        meta.setdefault("collection_name", collection_name)
                        docs.append((Document(page_content=text, metadata=meta), self._normalize_similarity_score(point.score)))

                meaningful_docs = [
                    (doc, score) for doc, score in docs
                    if len(doc.page_content.strip()) >= 25
                ]
                return meaningful_docs or docs
            except CollectionEmbeddingMismatchError:
                raise
            except Exception as batch_err:
                err_str = str(batch_err).lower()
                if "vector dimension" in err_str or "dimension error" in err_str or "wrong input" in err_str or "dim:" in err_str:
                    actual_dim = self.vs.get_collection_vector_dimension(collection_name) or (384 if self.vs.active_specs["dimension"] == 1536 else 1536)
                    actual_model = "BAAI/bge-small-en-v1.5" if actual_dim == 384 else "text-embedding-3-small"
                    raise CollectionEmbeddingMismatchError(
                        collection_name=collection_name,
                        expected_model=self.vs.active_specs["model"],
                        actual_model=actual_model,
                        expected_dim=self.vs.active_specs["dimension"],
                        actual_dim=actual_dim,
                    )
                logging.warning("Native async query_batch_points note for %s (%s); falling back cleanly.", collection_name, batch_err)

        async def _search_one_variant(variant: str, vec: Optional[List[float]] = None) -> List[Tuple[Document, float]]:
            v_docs: List[Tuple[Document, float]] = []
            try:
                if self.search_type == "mmr":
                    if self.vs.is_remote:
                        sim_res = await db.asimilarity_search_with_score(variant, k=self.fetch_k)
                        score_lookup = {
                            doc.page_content: self._normalize_similarity_score(score)
                            for doc, score in sim_res
                        }
                        mmr_docs = await db.amax_marginal_relevance_search(
                            variant,
                            k=self.k,
                            fetch_k=self.fetch_k,
                            lambda_mult=self.lambda_mult,
                        )
                    else:
                        sim_res = await asyncio.to_thread(db.similarity_search_with_score, variant, k=self.fetch_k)
                        score_lookup = {
                            doc.page_content: self._normalize_similarity_score(score)
                            for doc, score in sim_res
                        }
                        mmr_docs = await asyncio.to_thread(
                            db.max_marginal_relevance_search,
                            variant,
                            k=self.k,
                            fetch_k=self.fetch_k,
                            lambda_mult=self.lambda_mult,
                        )
                    v_docs.extend(
                        (doc, score_lookup.get(doc.page_content, 0.0)) for doc in mmr_docs
                    )
                else:
                    sim_res = None
                    t_q0 = time.perf_counter()
                    try:
                        if vec is not None and hasattr(db, "similarity_search_with_score_by_vector"):
                            sim_res = await asyncio.to_thread(db.similarity_search_with_score_by_vector, vec, k=self.fetch_k)
                        elif self.vs.is_remote:
                            sim_res = await db.asimilarity_search_with_score(variant, k=self.fetch_k)
                        else:
                            sim_res = await asyncio.to_thread(db.similarity_search_with_score, variant, k=self.fetch_k)
                    except (httpx.TimeoutException, httpx.NetworkError) as net_err:
                        logging.warning("Qdrant search timeout/network glitch on variant %r: %s. Retrying once...", variant[:30], net_err)
                        await asyncio.sleep(1.0)
                        try:
                            if vec is not None and hasattr(db, "similarity_search_with_score_by_vector"):
                                sim_res = await asyncio.to_thread(db.similarity_search_with_score_by_vector, vec, k=self.fetch_k)
                            else:
                                sim_res = await asyncio.to_thread(db.similarity_search_with_score, variant, k=self.fetch_k)
                        except Exception as retry_err:
                            logging.error("Qdrant retry search also failed: %s", retry_err)
                            sim_res = []

                    q_dur_ms = (time.perf_counter() - t_q0) * 1000.0
                    try:
                        from src.utils.perf import record_rag_qdrant
                        record_rag_qdrant(q_dur_ms)
                    except Exception:
                        pass

                    if sim_res:
                        v_docs.extend(
                            (doc, self._normalize_similarity_score(score))
                            for doc, score in sim_res
                        )
            except CollectionEmbeddingMismatchError:
                raise
            except Exception as search_err:
                err_str = str(search_err).lower()
                if "timeout" in err_str or "timed out" in err_str or "read operation" in err_str:
                    logging.warning("Recovering from Qdrant timeout in collection %s: %s", collection_name, search_err)
                    return []
                if "vector dimension" in err_str or "dimension error" in err_str or "wrong input" in err_str or "dim:" in err_str:
                    actual_dim = self.vs.get_collection_vector_dimension(collection_name) or (384 if self.vs.active_specs["dimension"] == 1536 else 1536)
                    actual_model = "BAAI/bge-small-en-v1.5" if actual_dim == 384 else "text-embedding-3-small"
                    raise CollectionEmbeddingMismatchError(
                        collection_name=collection_name,
                        expected_model=self.vs.active_specs["model"],
                        actual_model=actual_model,
                        expected_dim=self.vs.active_specs["dimension"],
                        actual_dim=actual_dim,
                    )
                logging.warning("Error searching collection %s: %s", collection_name, search_err)
                return []
            return v_docs

        if variant_vectors and len(variant_vectors) == len(query_variants):
            variant_results = await asyncio.gather(*[_search_one_variant(v, vec=vec) for v, vec in zip(query_variants, variant_vectors)])
        else:
            variant_results = await asyncio.gather(*[_search_one_variant(v) for v in query_variants])
        docs: List[Tuple[Document, float]] = []
        for v_res in variant_results:
            docs.extend(v_res)

        for doc, _ in docs:
            doc.metadata.setdefault("collection_name", collection_name)

        # Purge tiny single-word noise chunks (e.g. isolated table cells like 'to', 'chart', 'Quiz:')
        meaningful_docs = [
            (doc, score) for doc, score in docs
            if len(doc.page_content.strip()) >= 25
        ]
        return meaningful_docs or docs

    def _get_cached_db(self, collection_name: str) -> QdrantVectorStore:
        if collection_name in _qdrant_db_cache:
            return _qdrant_db_cache[collection_name]

        # Enforce dimension compatibility check before constructing vector store
        t_dim0 = time.perf_counter()
        self.vs.verify_collection_compatibility(collection_name)
        try:
            from src.utils.perf import record_rag_dim_check
            record_rag_dim_check((time.perf_counter() - t_dim0) * 1000.0)
        except Exception:
            pass
        client = self.vs._client()
        _qdrant_db_cache[collection_name] = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=self.vs.embedding_model,
        )
        return _qdrant_db_cache[collection_name]

    def _rerank_documents(
        self,
        query: str,
        docs: List[Tuple[Document, float]],
    ) -> List[Tuple[Document, float, float]]:
        query_terms = self._tokenize(query)
        meaningful_query_terms = {
            t for t in query_terms if t not in STOP_WORDS and len(t) > 2
        }
        query_phrases = self._extract_phrases(query)
        deduped = {}

        for doc, semantic_score in docs:
            content_clean = doc.page_content.strip()
            # Discard short fragments that cannot provide meaningful context to the LLM
            if len(content_clean) < 25:
                continue

            key = (
                doc.page_content,
                str(doc.metadata.get("source", "")),
                str(doc.metadata.get("page", "")),
                str(doc.metadata.get("timestamp", "")),
            )
            content_terms = self._tokenize(doc.page_content)

            # Meaningful keyword overlap calculation
            if meaningful_query_terms:
                matching_terms = meaningful_query_terms & content_terms
                term_overlap = len(matching_terms)
                overlap_ratio = term_overlap / len(meaningful_query_terms)
            else:
                matching_terms = query_terms & content_terms
                term_overlap = len(matching_terms)
                overlap_ratio = term_overlap / max(len(query_terms), 1)

            text_lower = doc.page_content.lower()
            metadata_text = " ".join(
                str(value).lower() for value in doc.metadata.values() if value is not None
            )

            bonus = 0.0
            if "project" in query_terms and "project" in text_lower:
                bonus += 2.0
            if "experience" in query_terms and "experience" in text_lower:
                bonus += 2.0
            if "summary" in query_terms and doc.metadata.get("type") == "youtube":
                bonus += 2.0
            if any(phrase and phrase in text_lower for phrase in query_phrases):
                bonus += 6.0
            if any(term in metadata_text for term in meaningful_query_terms if len(term) > 3):
                bonus += 2.0
            if self._looks_like_structured_answer(query_terms, text_lower):
                bonus += 2.0

            # Exact matching for specific topic keywords: gantt, chart, cost, estimate, etc.
            specific_topics = {"gantt", "chart", "cost", "estimate", "budget", "schedule", "timeline", "milestone", "activities", "duration"}
            topic_matches = query_terms & specific_topics & content_terms
            if topic_matches:
                bonus += min(4.0 * len(topic_matches), 8.0)

            # Specific proper names or non-stopword tokens in query (like "arpit", "dezlor")
            query_entity_tokens = {t for t in meaningful_query_terms if t not in specific_topics and len(t) > 3}
            entity_matches = query_entity_tokens & content_terms
            if entity_matches:
                bonus += min(2.5 * len(entity_matches), 10.0)

            # Author and creator front-matter boosts
            is_author_query = bool(query_terms & {"author", "writer", "written", "creator", "submitted", "prepared", "student", "intern", "who"})
            if is_author_query:
                if any(m in text_lower for m in ["prepared by", "submitted by", "author", "student name", "guided by", "written by", "roll no", "enrollment"]):
                    bonus += 5.0
                if doc.metadata.get("page") in (0, 1) or doc.metadata.get("doc_index", 99) <= 1:
                    bonus += 3.0

            # Project name and title front-matter boost
            is_title_query = bool(query_terms & {"project", "title", "topic", "name"})
            if is_title_query:
                if any(m in text_lower for m in ["project name", "project title", "title of the project", "author"]):
                    bonus += 5.0
                if doc.metadata.get("page") in (0, 1) or doc.metadata.get("doc_index", 99) <= 1:
                    bonus += 3.0

            has_relevance = term_overlap > 0 or semantic_score >= 0.45 or bonus > 0
            locator_bonus = 1.0 if (has_relevance and doc.metadata.get("page") is not None) else 0.0
            heading_bonus = 2.0 if (has_relevance and self._has_heading_signal(text_lower)) else 0.0
            lexical_boost = min(overlap_ratio * 20.0, 20.0)

            # Base score strongly driven by semantic confidence (0.0 to 1.0 -> 0.0 to 60.0)
            base_semantic_score = semantic_score * 60.0
            final_score = base_semantic_score + lexical_boost + bonus + locator_bonus + heading_bonus

            # Index & Glossary page penalty:
            # Prevents textbook index pages or keyword listings (e.g. "Chess, 2 Chord, 575 ... CNN, 326")
            # from dominating explanation chapters when the user did not ask for an index.
            is_index = bool(
                re.search(r"(?i)\bindex\b\s*\n\s*[a-z],\s*\d+", text_lower)
                or re.search(r"(?i)^index\s*\n", text_lower)
                or len(re.findall(r"\b[a-zA-Z\s\-]{3,30},\s*\d{1,4}\b", text_lower)) >= 4
            )
            if is_index and not any(k in query_terms for k in ("index", "page", "where", "location")):
                final_score *= 0.1

            stored = deduped.get(key)
            if stored is None or final_score > stored[0]:
                deduped[key] = (final_score, doc, semantic_score)

        ranked = sorted(
            deduped.values(),
            key=lambda item: item[0],
            reverse=True,
        )
        return [(item[1], item[0], item[2]) for item in ranked]

    @staticmethod
    def _normalize_similarity_score(score: float | None) -> float:
        if score is None:
            return 0.0
        try:
            value = float(score)
        except (TypeError, ValueError):
            return 0.0

        # Cosine similarity in Qdrant ranges in [-1.0, 1.0], typically [0.0, 1.0] for normalized embeddings.
        # Higher score = more similar. Never invert low scores.
        if value < 0.0:
            return 0.0
        if value <= 1.0:
            return value
        return max(0.0, min(1.0, 1.0 / (1.0 + value)))

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", (text or "").lower()))

    @staticmethod
    def _extract_phrases(text: str) -> List[str]:
        quoted = re.findall(r'"([^"]+)"', text or "")
        if quoted:
            return [item.strip().lower() for item in quoted if item.strip()]

        words = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP_WORDS]
        counts = Counter(words)
        phrases = [
            " ".join(words[index : index + 2])
            for index in range(len(words) - 1)
            if counts[words[index]] == 1 and counts[words[index + 1]] == 1
        ]
        return phrases[:3]

    def _build_query_variants(self, query: str) -> List[str]:
        normalized = " ".join((query or "").split())
        tokens = re.findall(r"[a-z0-9]+", normalized.lower())
        variants = [normalized]

        significant = [token for token in tokens if token not in STOP_WORDS and len(token) > 2]
        if significant:
            variants.append(" ".join(significant[:8]))
        if len(tokens) > 5:
            variants.append(" ".join(tokens[:5]))

        # Domain-aware query expansions
        token_set = set(tokens)
        ACRONYM_MAP = {
            "cnn": "convolutional neural network convolutional networks",
            "cnns": "convolutional neural networks convolutional networks",
            "rnn": "recurrent neural network",
            "rnns": "recurrent neural networks",
            "lstm": "long short term memory",
            "gan": "generative adversarial network",
            "nlp": "natural language processing",
            "cv": "computer vision",
            "llm": "large language model",
        }
        for token in tokens:
            if token in ACRONYM_MAP:
                variants.append(ACRONYM_MAP[token])
                variants.append(f"{token} {ACRONYM_MAP[token]}")

        if token_set & {"author", "writer", "written", "creator", "submitted", "prepared", "student", "who"}:
            variants.append("submitted by prepared by author student name")
            variants.append("prepared by")
            variants.append("submitted by")
        if token_set & {"project", "title", "name", "topic"}:
            variants.append("project title overview abstract report")
            variants.append("project name author")
        if token_set & {"gantt", "chart", "schedule", "timeline"}:
            variants.append("gantt chart project schedule timeline activities weeks")
        if token_set & {"cost", "estimate", "budget", "price"}:
            variants.append("cost estimate project budget expenditure total cost")

        # Proper names / distinct entities in query
        proper_names = [w.lower() for w in re.findall(r"\b[A-Z][a-z0-9]+\b", query) if w.lower() not in STOP_WORDS]
        if proper_names:
            variants.append(f"{' '.join(proper_names)} project name author")

        deduped = [
            variant for index, variant in enumerate(variants)
            if variant and variant not in variants[:index]
        ]
        return deduped[: self.max_query_variants]

    @staticmethod
    def _looks_like_structured_answer(query_terms: set[str], text_lower: str) -> bool:
        structured_terms = {
            "list", "steps", "points", "summary", "table",
            "responsibilities", "skills", "experience", "projects", "education",
        }
        return bool(query_terms & structured_terms) and any(
            marker in text_lower
            for marker in [":", "-", "1.", "2.", "project", "experience", "summary"]
        )

    @staticmethod
    def _has_heading_signal(text_lower: str) -> bool:
        lines = [line.strip() for line in text_lower.splitlines() if line.strip()]
        if not lines:
            return False
        first_line = lines[0]
        return len(first_line) < 80 and any(char.isalpha() for char in first_line)

    @traceable(run_type="retriever", name="get_full_context")
    async def get_full_context(self, max_chars: int = 6000) -> List[Document]:
        """Return chunks in original document order asynchronously."""
        try:
            target_collections = await self._resolve_target_collections()
            if not target_collections:
                logging.info("get_full_context: no target collections to retrieve (session has no documents)")
                return []

            all_docs: List[Document] = []
            for collection_name in target_collections:
                vs = VectorStore(collection_name=collection_name)
                docs = await vs.aget_all_documents()
                docs.sort(key=lambda d: d.metadata.get("doc_index", 0))
                all_docs.extend(docs)

            total_chars = 0
            selected: List[Document] = []
            for doc in all_docs:
                doc_len = len(doc.page_content)
                if total_chars + doc_len > max_chars and selected:
                    break
                selected.append(doc)
                total_chars += doc_len

            return selected
        except (CollectionNotFoundError, KnowledgeBaseEmptyError, CollectionEmbeddingMismatchError):
            raise
        except (VectorStoreUnavailableError, Exception) as e:
            logging.warning("⚡ get_full_context: Qdrant unavailable (%s), falling back to PostgreSQL attachment chunks", e)
            fallback_docs = await self._fallback_retrieve_from_postgres("", target_collections or self.collection_names)
            return [d for d, _, _ in fallback_docs]
