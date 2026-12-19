"""
populate_golden_context.py
--------------------------
Populates `Evaluation/Generation_eval/golden_dataset.json` with real chunks
and deterministic citations retrieved directly from the `eval_corpus` collection
stored in `data/qdrant_storage`.

Usage:
    python Evaluation/Generation_eval/populate_golden_context.py
    python Evaluation/Generation_eval/populate_golden_context.py --top-k 4
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

from src.components.embedder import Embedder

GOLDEN_DATASET_PATH = PROJECT_ROOT / "Evaluation" / "Generation_eval" / "golden_dataset.json"
QDRANT_STORAGE_PATH = PROJECT_ROOT / "data" / "qdrant_storage"
COLLECTION_NAME = "eval_corpus"


def format_source_label(metadata: dict) -> str:
    source = metadata.get("source") or metadata.get("name") or metadata.get("filename") or "Unknown source"
    label = str(source).strip().replace("\\", "/")
    if "/" in label:
        label = label.split("/")[-1]
    # Clean up plus signs often present in textbook file names
    label = label.replace("+", " ")
    return label or "Unknown source"


def format_locator(metadata: dict) -> str:
    page = metadata.get("page")
    if page is not None:
        try:
            return f"page {int(page) + 1}"
        except (TypeError, ValueError):
            return f"page {page}"
    return "page 1"


def get_qdrant_client() -> Tuple[QdrantClient, str]:
    """Connects to local Qdrant storage with fallback to remote daemon if running."""
    # 1. Local disk storage
    if QDRANT_STORAGE_PATH.exists():
        try:
            client = QdrantClient(path=str(QDRANT_STORAGE_PATH.resolve()))
            colls = [c.name for c in client.get_collections().collections]
            if COLLECTION_NAME in colls:
                print(f"🔌 Connected to local disk Qdrant at: {QDRANT_STORAGE_PATH}")
                return client, str(QDRANT_STORAGE_PATH)
        except Exception as e:
            print(f"⚠️ Notice: Local disk locked or inaccessible: {e}")

    # 2. Remote Docker fallback
    try:
        remote_url = "http://localhost:6333"
        remote_client = QdrantClient(url=remote_url, timeout=3)
        colls = [c.name for c in remote_client.get_collections().collections]
        if COLLECTION_NAME in colls:
            print(f"🔌 Connected to remote Qdrant at: {remote_url}")
            return remote_client, remote_url
    except Exception:
        pass

    # Direct connection attempt on local path
    print(f"🔌 Connecting directly to: {QDRANT_STORAGE_PATH}")
    return QdrantClient(path=str(QDRANT_STORAGE_PATH.resolve())), str(QDRANT_STORAGE_PATH)


def populate(top_k: int = 4):
    print("=" * 70)
    print("  Populating Golden Dataset Context & Citations from eval_corpus")
    print(f"  Target File: {GOLDEN_DATASET_PATH}")
    print("=" * 70)

    if not GOLDEN_DATASET_PATH.exists():
        print(f"❌ Error: Golden dataset not found at {GOLDEN_DATASET_PATH}")
        sys.exit(1)

    client, active_storage = get_qdrant_client()
    collections = [c.name for c in client.get_collections().collections]
    print(f"📦 Collections in Qdrant: {collections}")

    if COLLECTION_NAME not in collections:
        print(f"❌ Error: '{COLLECTION_NAME}' collection not found in {active_storage}!")
        print(f"   Please run `python Evaluation/reingest_eval_corpus.py` to ingest the PDFs first.")
        sys.exit(1)

    info = client.get_collection(COLLECTION_NAME)
    print(f"✅ Found '{COLLECTION_NAME}' with {info.points_count} points in storage.")

    if info.points_count == 0:
        print(f"❌ Error: '{COLLECTION_NAME}' is empty (0 points). Ingestion may still be in progress.")
        sys.exit(1)

    print("🧠 Loading embedding model...")
    embedder = Embedder()
    query_embed_model = embedder.get_embedding_model(for_query=True)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=query_embed_model,
    )

    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"📂 Loaded {len(dataset)} items from golden dataset.")
    populated_count = 0

    for idx, item in enumerate(dataset, start=1):
        qid = item.get("query_id", f"q{idx:03d}")
        query = item.get("query", "")
        source_book = item.get("source_book", "")
        is_adv = item.get("is_adversarial", False)

        if is_adv:
            item["context"] = []
            item["expected_citation"] = None
            print(f"[{idx}/{len(dataset)}] {qid}: Adversarial query -> Context set to []")
            continue

        print(f"\n[{idx}/{len(dataset)}] {qid}: Retrieving for: \"{query[:60]}...\"")

        # Normalize book name matching (handles + and _ differences)
        target_norm = source_book.lower().replace("+", "_").replace(" ", "_")

        # Fetch more candidates to filter by target source book if specified
        raw_results = vector_store.similarity_search_with_score(query, k=top_k * 3)

        book_matches = []
        other_matches = []
        for doc, score in raw_results:
            doc_source = str(doc.metadata.get("source", "")).lower().replace("+", "_").replace(" ", "_")
            if target_norm and (target_norm in doc_source or doc_source in target_norm):
                book_matches.append(doc)
            else:
                other_matches.append(doc)

        # Prioritize matching book, fallback to best score
        chosen_docs = (book_matches + other_matches)[:top_k]

        if not chosen_docs:
            print(f"   ⚠️ No chunks retrieved for {qid}")
            item["context"] = []
            item["expected_citation"] = None
            continue

        # Extract context
        context_chunks = [d.page_content.strip() for d in chosen_docs if d.page_content.strip()]
        item["context"] = context_chunks

        # Build clean deterministic expected citation from top match
        top_doc = chosen_docs[0]
        meta = top_doc.metadata or {}
        src_label = format_source_label(meta)
        locator = format_locator(meta)
        citation = f"{src_label} - {locator}"
        item["expected_citation"] = citation

        print(f"   ✅ Context: {len(context_chunks)} chunks | Citation: {citation}")
        populated_count += 1

    # Save back to file
    with open(GOLDEN_DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=4)

    print("\n" + "=" * 70)
    print(f"🎉 Successfully populated {populated_count} non-adversarial queries in:")
    print(f"   {GOLDEN_DATASET_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Populate golden context and citation from eval_corpus.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of context chunks per query")
    args = parser.parse_args()

    populate(top_k=args.top_k)
