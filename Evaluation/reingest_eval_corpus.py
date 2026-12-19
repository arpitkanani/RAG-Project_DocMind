"""
reingest_eval_corpus.py
-----------------------
Ingests evaluation textbooks directly into Qdrant Cloud ('eval_corpus' collection)
using DocuVortex's production components:
  - DocumentLoader (PyMuPDF / fitz for exact glyph & layout preservation)
  - TextSplitter (RecursiveCharacterTextSplitter with config.yaml parameters)
  - Embedder (Azure OpenAI text-embedding-3-small, 1536 dims, or BGE fallback)
  - QdrantVectorStore / Cloud Qdrant client

Key Features:
- Dynamic embedding resolution: Automatically sets collection vector dimension to
  1536 for Azure OpenAI 'text-embedding-3-small' (or 384 for BGE).
- Strict adherence to config/config.yaml chunking parameters (chunk_size: 1000, chunk_overlap: 150).
- Direct Qdrant Cloud connection via QDRANT_URL and QDRANT_API_KEY with 120s timeout.
- Exponential backoff retry loop for Azure OpenAI rate limits (TPM/RPM) and network hiccups.
- Live progress intervals: Displays chunk counts, batch timing, rates, and vector counts.
- Post-ingestion verification: Checks points in DB and executes a smoke test retrieval query.

Usage:
    python Evaluation/reingest_eval_corpus.py
    python Evaluation/reingest_eval_corpus.py --target cloud --provider azure --batch-size 50
    python Evaluation/reingest_eval_corpus.py --target local --provider bge
"""

import argparse
import os
import sys
import time
from datetime import datetime
from typing import Optional

# Prevent TensorFlow/Keras import conflicts
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.modules["tensorflow"] = None

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

import yaml
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from langchain_qdrant import QdrantVectorStore

from src.components.document_loader import DocumentLoader
from src.components.text_splitter import TextSplitter
from src.components.embedder import Embedder

COLLECTION_NAME = "eval_corpus"
STORAGE_LOCAL_PATH = os.path.join(PROJECT_ROOT, "data", "qdrant_storage")

BOOKS = [
    os.path.join(PROJECT_ROOT, "Evaluation", "data", "MachineLearningTomMitchell.pdf"),
    os.path.join(PROJECT_ROOT, "Evaluation", "data", "Deep+Learning+Ian+Goodfellow.pdf"),
]


def get_client(target: str = "auto") -> tuple[QdrantClient, str]:
    """Connects to Qdrant Cloud or local disk storage with explicit verification."""
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_key = os.getenv("QDRANT_API_KEY")

    if target == "local" or (target == "auto" and not qdrant_url):
        os.makedirs(STORAGE_LOCAL_PATH, exist_ok=True)
        client = QdrantClient(path=STORAGE_LOCAL_PATH)
        return client, f"Local Disk ({STORAGE_LOCAL_PATH})"

    # Cloud connection
    if not qdrant_url:
        print("❌ Error: QDRANT_URL is not set in .env")
        sys.exit(1)

    print(f"📡 Connecting to Qdrant Cloud: {qdrant_url}...")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=120)
    # Ping cloud cluster
    client.get_collections()
    return client, f"Qdrant Cloud ({qdrant_url})"


def reingest(
    target: str = "cloud",
    provider: Optional[str] = None,
    batch_size: int = 50,
    skip_recreate: bool = False,
    run_test_query: bool = True,
):
    start_total = time.time()
    print("=" * 80)
    print(f"  DocuVortex — Evaluation Corpus Ingestion ('{COLLECTION_NAME}')")
    print("=" * 80)

    # 1. Connect to Qdrant client
    client, dest_label = get_client(target)
    print(f"✓ Target Storage:    {dest_label}")

    # 2. Determine active embedding provider and specs
    resolved_provider = (provider or Embedder.get_active_provider()).strip().lower()
    specs = Embedder.get_model_specs(resolved_provider)
    model_name = specs["model"]
    vector_dim = specs["dimension"]

    print(f"✓ Embedding Provider: {resolved_provider.upper()} ({model_name})")
    print(f"✓ Vector Dimension:   {vector_dim} (Cosine Distance)")

    # 3. Read chunking configuration from config/config.yaml
    with open(os.path.join(PROJECT_ROOT, "config", "config.yaml"), "r") as f:
        raw_cfg = yaml.safe_load(f)
    splitter_cfg = raw_cfg.get("splitter", {})
    chunk_size = splitter_cfg.get("chunk_size", 1000)
    chunk_overlap = splitter_cfg.get("chunk_overlap", 150)
    strategy = splitter_cfg.get("strategy", "recursive")
    print(f"✓ Chunking Strategy:  {strategy} (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})")

    # 4. Collection Management (Delete & Recreate with target dimensions)
    existing_colls = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing_colls:
        if skip_recreate:
            print(f"ℹ️  Collection '{COLLECTION_NAME}' already exists. Skipping re-creation (--skip-recreate).")
        else:
            print(f"🗑️  Collection '{COLLECTION_NAME}' exists. Re-creating with {vector_dim} dims for fresh ingestion...")
            client.delete_collection(COLLECTION_NAME)
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=rest.VectorParams(size=vector_dim, distance=rest.Distance.COSINE),
            )
            print(f"✅ Collection '{COLLECTION_NAME}' created ({vector_dim} dims, Cosine).")
    else:
        print(f"🔨 Creating collection '{COLLECTION_NAME}' ({vector_dim} dims, Cosine)...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=rest.VectorParams(size=vector_dim, distance=rest.Distance.COSINE),
        )
        print(f"✅ Collection '{COLLECTION_NAME}' created successfully.")

    # 5. Initialize Embedder and VectorStore
    print(f"⚙️  Initializing Embedder for provider '{resolved_provider}'...")
    embedder = Embedder(provider=resolved_provider)
    doc_embedding_model = embedder.get_embedding_model(for_query=False)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=doc_embedding_model,
    )

    # 6. Initialize DocumentLoader and TextSplitter
    loader = DocumentLoader()
    splitter = TextSplitter()
    total_stored = 0

    print("-" * 80)

    # 7. Process each evaluation textbook
    for b_idx, book_path in enumerate(BOOKS, start=1):
        if not os.path.exists(book_path):
            print(f"⚠️ Warning: Evaluation file not found: {book_path}")
            continue

        fname = os.path.basename(book_path)
        print(f"\n[{b_idx}/{len(BOOKS)}] 📖 Loading & Parsing: {fname}")
        load_start = time.time()

        raw_docs = list(loader.load(book_path))
        chunks = splitter.split(raw_docs)
        print(
            f"   ✓ Extracted {len(raw_docs)} pages -> {len(chunks)} retrieval chunks "
            f"in {time.time() - load_start:.1f}s"
        )

        # Enrich chunk metadata for production parity
        for idx, chunk in enumerate(chunks):
            chunk.metadata["source"] = fname
            chunk.metadata["file_name"] = fname
            chunk.metadata["doc_index"] = total_stored + idx
            chunk.metadata["content_length"] = len(chunk.page_content)
            chunk.metadata["collection_name"] = COLLECTION_NAME
            chunk.metadata["embedding_model"] = model_name
            chunk.metadata["vector_dim"] = vector_dim

        total_batches = (len(chunks) + batch_size - 1) // batch_size
        print(f"   🚀 Ingesting in {total_batches} batches (batch_size={batch_size})...")

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            batch_num = (i // batch_size) + 1
            b_start = time.time()

            # Upload batch with resilient exponential backoff for Azure rate limits
            max_retries = 5
            for attempt in range(1, max_retries + 1):
                try:
                    vector_store.add_documents(batch)
                    break
                except Exception as batch_err:
                    if attempt == max_retries:
                        print(f"\n❌ Fatal: Failed batch {batch_num} after {max_retries} attempts: {batch_err}")
                        raise batch_err
                    wait_sec = 2 ** attempt
                    print(f"\n   ⚠️ Batch {batch_num} retry {attempt}/{max_retries} ({batch_err}). Pausing {wait_sec}s...")
                    time.sleep(wait_sec)

            b_elapsed = max(time.time() - b_start, 0.001)
            rate = len(batch) / b_elapsed
            total_stored += len(batch)

            print(
                f"   [Batch {batch_num:02d}/{total_batches:02d}] "
                f"Chunks {i + 1:4d}–{min(i + len(batch), len(chunks)):4d} uploaded "
                f"in {b_elapsed:.2f}s ({rate:.1f} chunks/s) | Total stored: {total_stored}"
            )

            # Polite pacing between batches to respect Azure TPM/RPM quotas
            time.sleep(0.15)

    # 8. Final Cloud Verification
    print("\n" + "=" * 80)
    try:
        coll_info = client.get_collection(COLLECTION_NAME)
        vector_count = getattr(coll_info, "points_count", total_stored)
        status = getattr(coll_info, "status", "unknown")
        print(f"🎉 INGESTION COMPLETE & VERIFIED ON {dest_label.upper()}!")
        print(f"   Collection:      '{COLLECTION_NAME}'")
        print(f"   Points in DB:    {vector_count}")
        print(f"   Status:          {status}")
        print(f"   Embedding Model: {model_name} ({vector_dim} dims)")
        print(f"   Total Elapsed:   {time.time() - start_total:.1f}s")
    except Exception as e:
        print(f"🎉 Ingestion finished with {total_stored} chunks (Verification notice: {e})")
    print("=" * 80)

    # 9. Smoke Test Retrieval
    if run_test_query:
        print("\n🔍 Running Smoke Test Query against 'eval_corpus'...")
        try:
            query_model = embedder.get_embedding_model(for_query=True)
            search_store = QdrantVectorStore(
                client=client,
                collection_name=COLLECTION_NAME,
                embedding=query_model,
            )
            test_q = "What is the definition of machine learning?"
            results = search_store.similarity_search_with_score(test_q, k=2)
            print(f"   Query: \"{test_q}\"")
            for r_idx, (doc, score) in enumerate(results, start=1):
                preview = doc.page_content.replace("\n", " ")[:140]
                src = doc.metadata.get("file_name", "unknown")
                page = doc.metadata.get("page", "?")
                print(f"   [{r_idx}] Score: {score:.4f} | Source: {src} (p. {page})")
                print(f"       Passage: \"{preview}...\"")
            print("✅ Smoke test retrieval succeeded! Evaluation corpus is ready.")
        except Exception as q_err:
            print(f"⚠️ Smoke test retrieval notice: {q_err}")

    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest evaluation textbooks into Qdrant Cloud.")
    parser.add_argument(
        "--target",
        type=str,
        choices=["auto", "cloud", "local"],
        default="cloud",
        help="Storage target: 'cloud', 'local', or 'auto' (default: cloud)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["azure", "bge", "auto"],
        default="azure",
        help="Embedding provider: 'azure' (1536 dims, default), 'bge' (384 dims), or 'auto'",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size for vector ingestion (default: 50 for smooth network streaming)",
    )
    parser.add_argument(
        "--skip-recreate",
        action="store_true",
        help="Do not delete existing collection before ingestion",
    )
    parser.add_argument(
        "--no-test-query",
        action="store_true",
        help="Skip post-ingestion smoke test query",
    )
    args = parser.parse_args()

    reingest(
        target=args.target,
        provider=None if args.provider == "auto" else args.provider,
        batch_size=args.batch_size,
        skip_recreate=args.skip_recreate,
        run_test_query=not args.no_test_query,
    )
