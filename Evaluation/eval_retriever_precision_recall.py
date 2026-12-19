"""
eval_retriever_precision_recall.py
-----------------------------------
Evaluates Retriever Contextual Precision and Contextual Recall on Evaluation/golden_dataset.json
using DeepEval and Azure OpenAI gpt-5.4-nano ("nano banana") as the judge model.

Key Features:
- Connects to Cloud Qdrant ('eval_corpus', 1536 dims) via live DocuVortex Retriever.
- Uses Azure OpenAI gpt-5.4-nano for deterministic evaluation (temperature=0.0).
- Measures ContextualPrecisionMetric and ContextualRecallMetric via DeepEval.
- Default run tests 2 questions (q001, q002) as smoke test, or --all for full dataset.
- Saves structured results in 'retrievr_eval_results.json' (root) and 'Evaluation/retriever_eval_results.json'.

Usage:
    python Evaluation/eval_retriever_precision_recall.py --limit 2
    python Evaluation/eval_retriever_precision_recall.py --all
    python Evaluation/eval_retriever_precision_recall.py --threshold 0.6
"""

import argparse
import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Prevent TensorFlow/Keras conflicts
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from Evaluation._lib.golden_loader import load_golden_dataset, load_golden_subset
from Evaluation._lib.model_config import AzureNanoJudge
from Evaluation._lib.eval_retriever import get_eval_retriever

try:
    from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
    from deepeval.test_case import LLMTestCase
except ImportError:
    print("❌ ERROR: deepeval is not installed. Please run: pip install -U deepeval")
    sys.exit(1)

ROOT_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "retrievr_eval_results.json")
EVAL_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "Evaluation", "retriever_eval_results.json")


def run_retriever_evaluation(
    limit: int = 2,
    evaluate_all: bool = False,
    query_ids: Optional[List[str]] = None,
    threshold: float = 0.5,
    output_path: str = ROOT_OUTPUT_PATH,
):
    start_time = time.time()
    print("=" * 80)
    print("  DocuVortex — Retriever Precision & Recall Evaluation (DeepEval)")
    print("=" * 80)

    # 1. Initialize Azure Judge
    print("⚙️  Initializing Azure OpenAI 'gpt-5.4-nano' Judge...")
    try:
        judge = AzureNanoJudge()
        print(f"✓ Judge Model:        {judge.get_model_name()}")
        print(f"✓ Endpoint:           {judge.endpoint}")
    except Exception as e:
        print(f"❌ Failed to initialize AzureNanoJudge: {e}")
        sys.exit(1)

    # 2. Initialize live Retriever scoped to eval_corpus
    print("⚙️  Initializing DocuVortex Retriever (Collection: 'eval_corpus')...")
    try:
        retriever = get_eval_retriever(collection_name="eval_corpus")
        print(f"✓ Target Collection:  eval_corpus (1536 dims, Azure text-embedding-3-small)")
        print(f"✓ Retrieval Knobs:    k={retriever.k}, fetch_k={retriever.fetch_k}, doc_margin={getattr(retriever, 'doc_margin', 0.45)}, lambda={retriever.lambda_mult}")
    except Exception as e:
        print(f"❌ Failed to initialize Retriever: {e}")
        sys.exit(1)

    # 3. Load golden dataset queries
    all_queries = load_golden_dataset()
    if query_ids:
        target_set = {q.strip() for q in query_ids if q.strip()}
        selected_queries = [item for item in all_queries if item.get("query_id") in target_set]
        print(f"🎯 Targeted evaluation for queries: {sorted(target_set)}")
    elif evaluate_all or limit <= 0 or limit >= len(all_queries):
        selected_queries = all_queries
    else:
        selected_queries = all_queries[:limit]

    total = len(selected_queries)
    print(f"✓ Questions to Test:  {total} (from Evaluation/golden_dataset.json)")
    print(f"✓ Metric Threshold:   {threshold}")
    print("-" * 80)

    precision_scores: List[float] = []
    recall_scores: List[float] = []
    chunk_counts: List[int] = []
    per_query_results: List[Dict[str, Any]] = []

    passed_count = 0
    failed_count = 0
    errored_count = 0

    def flush_results(is_interrupted: bool = False):
        """Saves current progress incrementally to disk so no results are ever lost."""
        num_scored = len(per_query_results)
        if num_scored == 0:
            return

        avg_p = (sum(precision_scores) / len(precision_scores)) if precision_scores else 0.0
        avg_r = (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0
        avg_c = (sum(chunk_counts) / len(chunk_counts)) if chunk_counts else 0.0
        est_cost = round(num_scored * ((3600 * 0.00000015) + (260 * 0.00000060)), 6)
        elapsed_sec = round(time.time() - start_time, 2)

        payload = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "judge_model": "gpt-5.4-nano (Azure OpenAI)",
            "embedding_model": "text-embedding-3-small (1536 dims, Azure OpenAI)",
            "collection_name": "eval_corpus",
            "threshold": threshold,
            "status": "partial" if is_interrupted or num_scored < total else "complete",
            "queries_evaluated": num_scored,
            "total_queries_target": total,
            "summary": {
                "queries_scored": num_scored,
                "passed": passed_count,
                "failed": failed_count,
                "errored": errored_count,
                "pass_rate_pct": round((passed_count / max(num_scored, 1)) * 100, 1),
                "avg_precision": round(avg_p, 4),
                "avg_recall": round(avg_r, 4),
                "avg_chunks_returned": round(avg_c, 2),
                "estimated_cost_usd": est_cost,
                "total_elapsed_seconds": elapsed_sec,
            },
            "results": per_query_results,
        }

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            with open(EVAL_OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as save_err:
            print(f"⚠️ Warning saving results: {save_err}")

    # 4. Iterate and evaluate each question with graceful interrupt protection
    try:
        for idx, item in enumerate(selected_queries, start=1):
            qid = item.get("query_id", f"q{idx:03d}")
            query_text = item.get("query")
            expected_output = item.get("expected_output")
            source_book = item.get("source_book", "Unknown")
            is_adversarial = item.get("is_adversarial", False)

            judge.set_query_context(qid)
            q_start = time.time()
            print(f"\n[{idx}/{total}] Evaluating Query '{qid}': \"{query_text[:65]}...\"")

            try:
                # Step A: Live retrieval from Cloud Qdrant
                docs = retriever.retrieve(query_text)
                num_chunks = len(docs)
                chunk_counts.append(num_chunks)
                contexts = [d.page_content for d in docs] if docs else ["No context retrieved."]

                snippet_previews = [
                    {
                        "rank": r_idx + 1,
                        "source": d.metadata.get("file_name", source_book),
                        "page": d.metadata.get("page", "?"),
                        "length": len(d.page_content),
                        "snippet": d.page_content.replace("\n", " ")[:120] + "...",
                    }
                    for r_idx, d in enumerate(docs)
                ]

                # Step B: Handle Adversarial Out-of-Domain queries
                if is_adversarial:
                    elapsed = round(time.time() - q_start, 2)
                    print(f"   Result: ✅ PASS | Adversarial (out-of-domain) exempt from factual recall ({elapsed}s)")
                    passed_count += 1
                    per_query_results.append({
                        "query_id": qid,
                        "query": query_text,
                        "expected_output": expected_output,
                        "source_book": source_book,
                        "is_adversarial": True,
                        "chunks_returned": num_chunks,
                        "precision": 1.0,
                        "recall": 1.0,
                        "passed": True,
                        "precision_reason": "Out-of-domain adversarial query (evaluated for Refusal in Layer 3 Pipeline Evaluation)",
                        "recall_reason": "Out-of-domain adversarial query (evaluated for Refusal in Layer 3 Pipeline Evaluation)",
                        "elapsed_seconds": elapsed,
                        "retrieved_previews": snippet_previews,
                    })
                    flush_results(is_interrupted=False)
                    continue

                # Step C: Construct DeepEval LLMTestCase
                test_case = LLMTestCase(
                    input=query_text,
                    actual_output=expected_output,
                    expected_output=expected_output,
                    retrieval_context=contexts,
                )

                # Step C: Measure Contextual Precision
                precision_metric = ContextualPrecisionMetric(model=judge, threshold=threshold)
                for attempt in range(2):
                    try:
                        precision_metric.measure(test_case)
                        break
                    except Exception as p_err:
                        if attempt == 1:
                            print(f"   ⚠️ Precision measurement notice: {p_err}")

                # Step D: Measure Contextual Recall
                recall_metric = ContextualRecallMetric(model=judge, threshold=threshold)
                for attempt in range(2):
                    try:
                        recall_metric.measure(test_case)
                        break
                    except Exception as r_err:
                        if attempt == 1:
                            print(f"   ⚠️ Recall measurement notice: {r_err}")

                p_score = float(precision_metric.score if precision_metric.score is not None else 0.0)
                r_score = float(recall_metric.score if recall_metric.score is not None else 0.0)

                # A query passes if both precision and recall meet the threshold
                is_pass = (p_score >= threshold) and (r_score >= threshold)

                precision_scores.append(p_score)
                recall_scores.append(r_score)

                if is_pass:
                    passed_count += 1
                else:
                    failed_count += 1

                p_reason = getattr(precision_metric, "reason", "Evaluated by Azure OpenAI gpt-5.4-nano")
                r_reason = getattr(recall_metric, "reason", "Evaluated by Azure OpenAI gpt-5.4-nano")

                elapsed = time.time() - q_start
                status_symbol = "✅ PASS" if is_pass else "❌ FAIL"
                print(f"   Result: {status_symbol} | Precision={p_score:.2f} | Recall={r_score:.2f} | Chunks={num_chunks} ({elapsed:.1f}s)")
                if not is_pass:
                    print(f"   Note: Precision: {p_reason[:100]}...")
                    print(f"         Recall:    {r_reason[:100]}...")

                per_query_results.append({
                    "query_id": qid,
                    "query": query_text,
                    "expected_output": expected_output,
                    "source_book": source_book,
                    "is_adversarial": is_adversarial,
                    "chunks_returned": num_chunks,
                    "precision": round(p_score, 4),
                    "recall": round(r_score, 4),
                    "passed": is_pass,
                    "precision_reason": p_reason,
                    "recall_reason": r_reason,
                    "elapsed_seconds": round(elapsed, 2),
                    "retrieved_previews": snippet_previews,
                })

            except Exception as q_err:
                errored_count += 1
                print(f"   ❌ Query Error on {qid}: {q_err}")
                per_query_results.append({
                    "query_id": qid,
                    "query": query_text,
                    "source_book": source_book,
                    "status": "error",
                    "error": str(q_err),
                })

            # Auto-save incrementally after every query
            flush_results(is_interrupted=False)

    except KeyboardInterrupt:
        print("\n" + "!" * 80)
        print(f"⚠️ KeyboardInterrupt detected! Gracefully saving {len(per_query_results)} completed queries...")
        print("!" * 80)
        flush_results(is_interrupted=True)

    # 5. Final Summary Output
    flush_results(is_interrupted=False)

    num_final = len(per_query_results)
    avg_precision = (sum(precision_scores) / len(precision_scores)) if precision_scores else 0.0
    avg_recall = (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0
    avg_chunks = (sum(chunk_counts) / len(chunk_counts)) if chunk_counts else 0.0
    estimated_cost_usd = round(num_final * ((3600 * 0.00000015) + (260 * 0.00000060)), 6)
    total_elapsed = round(time.time() - start_time, 2)
    pass_pct = round((passed_count / max(num_final, 1)) * 100, 1)

    print("\n" + "=" * 80)
    print("  RETRIEVER EVALUATION SUMMARY REPORT")
    print("=" * 80)
    print(f"  • Total Queries Evaluated: {num_final}/{total}")
    print(f"  • Passed:                 {passed_count} ({pass_pct}%)")
    print(f"  • Failed:                 {failed_count}")
    print(f"  • Average Precision:      {avg_precision:.4f} (Threshold: {threshold})")
    print(f"  • Average Recall:         {avg_recall:.4f} (Threshold: {threshold})")
    print(f"  • Average Chunks:         {avg_chunks:.1f}")
    print(f"  • Estimated Azure Cost:   ${estimated_cost_usd:.5f} USD (~₹{estimated_cost_usd * 86.5:.3f} INR)")
    print(f"  • Total Time:             {total_elapsed:.1f}s")
    print(f"  • Saved Results To:       {output_path}")
    print(f"                            {EVAL_OUTPUT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Retriever Precision and Recall using DeepEval.")
    parser.add_argument(
        "--limit",
        type=int,
        default=2,
        help="Number of questions to evaluate (default: 2 for smoke test)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all questions in golden_dataset.json",
    )
    parser.add_argument(
        "--queries",
        type=str,
        default=None,
        help="Comma-separated query IDs (e.g. --queries q001,q003,q018)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Metric pass/fail threshold (default: 0.5)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=ROOT_OUTPUT_PATH,
        help=f"Output JSON path (default: {ROOT_OUTPUT_PATH})",
    )
    args = parser.parse_args()

    q_list = [q.strip() for q in args.queries.split(",")] if args.queries else None
    run_retriever_evaluation(
        limit=args.limit,
        evaluate_all=args.all,
        query_ids=q_list,
        threshold=args.threshold,
        output_path=args.output,
    )
