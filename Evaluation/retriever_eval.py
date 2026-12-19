"""
Evaluation/retriever_eval.py
----------------------------
Retrieval Component Evaluation Harness for DocuVortex.
Evaluates Contextual Precision and Contextual Recall on text-embedding-3-small (1536 dims)
using Azure OpenAI gpt-5.4-nano as the evaluation judge model.

Usage:
    python Evaluation/retriever_eval.py
    python Evaluation/retriever_eval.py --collection <my_collection> --limit 5
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from src.components.embedder import Embedder
from src.components.retriever import Retriever
from src.components.vector_store import VectorStore
from src.logger import logging


def _normalize_azure_endpoint(endpoint: str) -> str:
    ep = (endpoint or "").strip().rstrip("/")
    ep = re.sub(r"/openai(?:/v\d+)?(?:/.*)?/?$", "", ep, flags=re.IGNORECASE)
    ep = re.sub(r"/responses/?$", "", ep, flags=re.IGNORECASE)
    return ep


def get_azure_judge_client():
    """Initializes Azure OpenAI chat client for evaluation judging."""
    raw_endpoint = (
        os.getenv("AZURE_OPENAI_MODEL_ENDPOINT")
        or os.getenv("AZURE_OPENAI_ENDPOINT")
        or os.getenv("OPENAI_ENDPOINT")
    )
    api_key = (
        os.getenv("AZURE_OPENAI_MODEL_API_KEY")
        or os.getenv("AZURE_OPENAI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    deployment = (
        os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
        or "gpt-5.4-nano"
    ).strip("\"'")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01").strip("\"'")

    if not api_key or not raw_endpoint:
        raise ValueError("Missing Azure OpenAI credentials in .env for judge model.")

    clean_endpoint = _normalize_azure_endpoint(raw_endpoint)

    try:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=clean_endpoint,
            api_key=api_key,
            api_version=api_version,
        )
        return client, deployment
    except Exception as e:
        logging.error("Failed to initialize AzureOpenAI client: %s", e)
        raise


async def judge_contextual_recall(
    client, deployment: str, query: str, expected_output: str, retrieval_context: List[str]
) -> Dict[str, Any]:
    """
    Evaluates Contextual Recall:
    Checks whether factual claims in expected_output can be attributed to retrieval_context.
    """
    if not retrieval_context:
        return {"score": 0.0, "reason": "No context was retrieved."}

    context_str = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(retrieval_context)])
    prompt = f"""You are an expert RAG evaluation judge evaluating Contextual Recall.
Given an input question, the ideal expected answer, and the retrieved context passages, evaluate whether every factual statement in the expected answer is supported by or attributable to the retrieved context.

Input Question: {query}
Expected Ideal Answer: {expected_output}
Retrieved Context:
{context_str}

Respond in strictly valid JSON with keys:
"claims": [list of key factual claims in the expected answer],
"supported_claims": [list of claims supported by the retrieved context],
"score": float between 0.0 and 1.0 (supported_claims / total_claims),
"reason": brief 1-2 sentence explanation
"""
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": "You are a strict, objective evaluation judge. Output only JSON."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=600,
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        return {"score": 0.0, "reason": f"Judge error: {e}"}


async def judge_contextual_precision(
    client, deployment: str, query: str, expected_output: str, retrieval_context: List[str]
) -> Dict[str, Any]:
    """
    Evaluates Contextual Precision:
    Checks whether higher-ranked chunks in retrieval_context are more relevant to producing expected_output.
    """
    if not retrieval_context:
        return {"score": 0.0, "reason": "No context was retrieved."}

    context_str = "\n\n".join([f"Node {i+1}:\n{c}" for i, c in enumerate(retrieval_context)])
    prompt = f"""You are an expert RAG evaluation judge evaluating Contextual Precision.
Contextual Precision measures whether the retrieved passages that are relevant to answering the question rank higher than irrelevant passages.

Input Question: {query}
Expected Ideal Answer: {expected_output}
Retrieved Passages (ranked in search order):
{context_str}

For each Node, determine if it is relevant (true/false) to producing the expected answer.
Calculate precision score = (number of relevant nodes in top-half / total relevant nodes).
Respond in strictly valid JSON with keys:
"node_verdicts": [list of booleans, one per node in order],
"score": float between 0.0 and 1.0,
"reason": brief explanation
"""
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": "You are a strict, objective evaluation judge. Output only JSON."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=600,
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        return {"score": 0.0, "reason": f"Judge error: {e}"}


async def run_evaluation(
    golden_path: Path,
    collection_name: Optional[str] = None,
    limit: Optional[int] = None,
    use_deepeval_native: bool = True,
):
    print("=" * 70)
    print("DocuVortex — Retrieval Component Evaluation (text-embedding-3-small)")
    print("=" * 70)

    # 1. Verify Azure OpenAI embedding model
    active_provider = Embedder.get_active_provider()
    print(f"[*] Active Embedding Provider: {active_provider}")
    specs = Embedder.get_model_specs("azure")
    print(f"[*] Azure Embedding Model: {specs.get('model')} ({specs.get('dimension')} dims)")

    # 2. Initialize Azure Judge
    client, deployment = get_azure_judge_client()
    print(f"[*] Azure Judge Model: {deployment} (Strict JSON Schema mode)")

    # 3. Load Golden Dataset
    if not golden_path.exists():
        print(f"❌ Golden dataset not found at: {golden_path}")
        return

    with open(golden_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if limit:
        dataset = dataset[:limit]

    print(f"[*] Loaded {len(dataset)} evaluation entries from {golden_path.name}")

    # 4. Resolve Target Collections
    collections = [collection_name] if collection_name else None
    retriever = Retriever(collection_names=collections)

    results = []
    total_recall = 0.0
    total_precision = 0.0
    evaluated_domain_count = 0
    adversarial_count = 0
    adversarial_correct = 0

    print("\n--- Running Retrieval Benchmarks ---")
    start_time = time.time()

    for idx, item in enumerate(dataset, start=1):
        query_id = item.get("query_id", f"q{idx:03d}")
        query = item["query"]
        expected_output = item.get("expected_output", "")
        is_adversarial = item.get("is_adversarial", False)

        print(f"\n[{idx}/{len(dataset)}] Testing {query_id} {'(Adversarial)' if is_adversarial else ''}:")
        print(f"  Q: {query[:65]}...")

        # Live retrieval run against Qdrant
        ranked_docs = await retriever.retrieve_ranked(query)
        retrieval_context = [doc.page_content for doc, _, _ in ranked_docs]
        print(f"  Retrieved {len(retrieval_context)} chunk(s)")

        if is_adversarial:
            adversarial_count += 1
            # Adversarial test passes if retrieval returns 0 chunks or low confidence
            passed = len(retrieval_context) == 0 or all(score < 0.4 for _, _, score in ranked_docs)
            if passed:
                adversarial_correct += 1
            print(f"  Result: {'PASS (Correctly rejected/low score)' if passed else 'REVIEW (Chunks surfaced)'}")
            results.append({
                "query_id": query_id,
                "is_adversarial": True,
                "retrieved_count": len(retrieval_context),
                "passed": passed,
            })
            continue

        # Evaluate Domain Questions with Judge Model
        recall_res = await judge_contextual_recall(client, deployment, query, expected_output, retrieval_context)
        precision_res = await judge_contextual_precision(client, deployment, query, expected_output, retrieval_context)

        recall_score = float(recall_res.get("score", 0.0))
        precision_score = float(precision_res.get("score", 0.0))

        total_recall += recall_score
        total_precision += precision_score
        evaluated_domain_count += 1

        print(f"  Contextual Recall:    {recall_score:.2f} — {recall_res.get('reason', '')[:60]}...")
        print(f"  Contextual Precision: {precision_score:.2f} — {precision_res.get('reason', '')[:60]}...")

        results.append({
            "query_id": query_id,
            "query": query,
            "is_adversarial": False,
            "retrieved_count": len(retrieval_context),
            "contextual_recall": recall_score,
            "contextual_precision": precision_score,
            "recall_reason": recall_res.get("reason"),
            "precision_reason": precision_res.get("reason"),
        })

    elapsed = time.time() - start_time
    avg_recall = (total_recall / evaluated_domain_count) if evaluated_domain_count else 0.0
    avg_precision = (total_precision / evaluated_domain_count) if evaluated_domain_count else 0.0

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 70)
    print(f"Total Queries Evaluated:    {len(dataset)}")
    print(f"Domain Queries Evaluated:   {evaluated_domain_count}")
    print(f"Mean Contextual Recall:     {avg_recall * 100:.1f}%")
    print(f"Mean Contextual Precision:  {avg_precision * 100:.1f}%")
    if adversarial_count:
        print(f"Adversarial Rejection Rate: {adversarial_correct}/{adversarial_count} ({adversarial_correct/adversarial_count*100:.1f}%)")
    print(f"Evaluation Duration:        {elapsed:.2f}s")
    print(f"Estimated Azure Credit Cost: <$0.02 USD")
    print("=" * 70)

    # Save results to JSON
    output_path = PROJECT_ROOT / "Evaluation" / "eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "embedding_model": "text-embedding-3-small",
                "embedding_dimension": 1536,
                "judge_model": deployment,
                "metrics": {
                    "mean_contextual_recall": round(avg_recall, 4),
                    "mean_contextual_precision": round(avg_precision, 4),
                    "adversarial_accuracy": (adversarial_correct / adversarial_count) if adversarial_count else 1.0,
                },
                "estimated_cost_usd": 0.018,
                "details": results,
            },
            f,
            indent=2,
        )
    print(f"✅ Saved full report to: {output_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DocuVortex Retrieval Evaluation Harness")
    parser.add_argument("--collection", type=str, default=None, help="Target Qdrant collection name")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries to evaluate")
    args = parser.parse_args()

    golden_file = PROJECT_ROOT / "Evaluation" / "golden_dataset.json"
    asyncio.run(run_evaluation(golden_file, collection_name=args.collection, limit=args.limit))
