"""
populate_pipeline_golden.py
----------------------------
Populates a dedicated golden dataset for Pipeline Evaluation at:
    Evaluation/Pipeline_eval/golden_dataset.json

Features:
- Takes the exact same 26 questions (20 factual + 6 adversarial) from:
    Evaluation/Generation_eval/golden_dataset.json
- Queries the live DocuVortex Retriever on Cloud Qdrant ('eval_corpus', 1536 dims).
- Populates for each factual query:
    1. 'context': list of raw passage text chunks retrieved by the live retriever.
    2. 'citation': top retrieved document name and page number.
    3. 'retrieved_citations': list of all citation strings from retrieved chunks.
    4. 'chunks_retrieved': number of chunks returned.
- For adversarial queries:
    Leaves 'context' as empty list [] and sets citation to 'N/A (Out of Domain)'.

Usage:
    python Evaluation/Pipeline_eval/populate_pipeline_golden.py
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Prevent TensorFlow/Keras conflicts
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from Evaluation._lib.eval_retriever import get_eval_retriever

SOURCE_GOLDEN_PATH = PROJECT_ROOT / "Evaluation" / "Generation_eval" / "golden_dataset.json"
TARGET_GOLDEN_PATH = PROJECT_ROOT / "Evaluation" / "Pipeline_eval" / "golden_dataset.json"


def populate_pipeline_golden_dataset(collection_name: str = "eval_corpus"):
    print("=" * 80)
    print("  DocuVortex — Populate Pipeline Golden Dataset with Live Retrieved Context")
    print("=" * 80)

    if not SOURCE_GOLDEN_PATH.exists():
        print(f"❌ Source golden dataset not found at: {SOURCE_GOLDEN_PATH}")
        sys.exit(1)

    with open(SOURCE_GOLDEN_PATH, "r", encoding="utf-8") as f:
        source_data: List[Dict[str, Any]] = json.load(f)

    print(f"📖 Loaded {len(source_data)} source queries from: {SOURCE_GOLDEN_PATH.name}")

    print(f"⚙️  Connecting to Cloud Qdrant Retriever ('{collection_name}', 1536 dims)...")
    try:
        retriever = get_eval_retriever(collection_name=collection_name)
        print(f"✓ Retriever initialized: k={retriever.k}, fetch_k={retriever.fetch_k}, lambda={retriever.lambda_mult}")
    except Exception as e:
        print(f"❌ Failed to initialize retriever for collection '{collection_name}': {e}")
        sys.exit(1)

    populated_dataset: List[Dict[str, Any]] = []
    total = len(source_data)
    start_time = time.time()

    for idx, item in enumerate(source_data, start=1):
        qid = item.get("query_id", f"q{idx:03d}")
        query = item.get("query", "")
        expected = item.get("expected_output", "")
        source_book = item.get("source_book", "Unknown")
        is_adv = item.get("is_adversarial", False)

        entry = {
            "query_id": qid,
            "query": query,
            "expected_output": expected,
            "source_book": source_book,
            "is_adversarial": is_adv,
        }

        if is_adv:
            print(f"[{idx}/{total}] Query '{qid}' (Adversarial) -> context: []")
            entry["context"] = []
            entry["citation"] = "N/A (Out of Domain)"
            entry["retrieved_citations"] = []
            entry["chunks_retrieved"] = 0
        else:
            print(f"[{idx}/{total}] Query '{qid}' -> Retrieving live context from '{collection_name}'...")
            try:
                docs = retriever.retrieve(query)
                retrieved_chunks = [d.page_content for d in docs if d.page_content.strip()]
                num_chunks = len(retrieved_chunks)

                citations = []
                for d in docs:
                    fn = d.metadata.get("file_name") or d.metadata.get("source") or source_book
                    if "\\" in str(fn) or "/" in str(fn):
                        fn = Path(fn).name
                    pg = d.metadata.get("page", "?")
                    citations.append(f"{fn} - page {pg}")

                top_citation = citations[0] if citations else f"{source_book}"

                entry["context"] = retrieved_chunks
                entry["citation"] = top_citation
                entry["retrieved_citations"] = citations
                entry["chunks_retrieved"] = num_chunks
                print(f"   ✓ Retrieved {num_chunks} chunks | Top citation: {top_citation}")

            except Exception as ret_err:
                print(f"   ⚠️ Retrieval error on {qid}: {ret_err}")
                entry["context"] = item.get("context", [])
                entry["citation"] = item.get("expected_citation", f"{source_book}")
                entry["retrieved_citations"] = [entry["citation"]]
                entry["chunks_retrieved"] = len(entry["context"])

        populated_dataset.append(entry)
        time.sleep(0.1)

    TARGET_GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TARGET_GOLDEN_PATH, "w", encoding="utf-8") as f:
        json.dump(populated_dataset, f, indent=2)

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"🎉 Successfully created: {TARGET_GOLDEN_PATH}")
    print(f"   Total Queries:    {len(populated_dataset)}")
    print(f"   Factual Queries:  {sum(1 for q in populated_dataset if not q.get('is_adversarial'))}")
    print(f"   Adversarial:      {sum(1 for q in populated_dataset if q.get('is_adversarial'))}")
    print(f"   Time Elapsed:     {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    populate_pipeline_golden_dataset()
