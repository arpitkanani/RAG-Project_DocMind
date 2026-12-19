import json
import os
import sys

# Ensure transformers avoids importing incompatible tensorflow/keras
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Evaluation._lib.golden_loader import load_golden_dataset
from Evaluation._lib.model_config import OllamaJudge
from Evaluation._lib.eval_retriever import get_eval_retriever

try:
    from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
    from deepeval.test_case import LLMTestCase
except ImportError:
    print("ERROR: deepeval is not installed. Please run: pip install deepeval ollama")
    sys.exit(1)

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")


def run_baseline_eval():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_file = os.path.join(REPORTS_DIR, "baseline_retriever.json")

    judge = OllamaJudge()
    queries = load_golden_dataset()
    retriever = get_eval_retriever()

    total = len(queries)
    scored = 0
    errored = 0
    passed_queries = 0
    failed_queries = 0

    precision_scores = []
    recall_scores = []
    chunk_counts = []
    per_query_results = []

    print(f"Running baseline retriever evaluation across {total} golden queries...")

    for idx, item in enumerate(queries, start=1):
        qid = item.get("query_id", f"q{idx:03d}")
        query_text = item.get("query")
        expected_output = item.get("expected_output")
        source_book = item.get("source_book", "Unknown")

        if hasattr(judge, "set_query_context"):
            judge.set_query_context(qid)

        try:
            docs = retriever.retrieve(query_text)
            contexts = [d.page_content for d in docs] if docs else ["No context retrieved."]
            num_chunks = len(docs)
            chunk_counts.append(num_chunks)

            test_case = LLMTestCase(
                input=query_text,
                actual_output=expected_output,
                expected_output=expected_output,
                retrieval_context=contexts,
            )

            precision_metric = ContextualPrecisionMetric(model=judge, threshold=0.5)
            recall_metric = ContextualRecallMetric(model=judge, threshold=0.5)

            # 2 retry attempts per metric
            for attempt in range(2):
                try:
                    precision_metric.measure(test_case)
                    break
                except Exception:
                    if attempt == 1:
                        raise

            for attempt in range(2):
                try:
                    recall_metric.measure(test_case)
                    break
                except Exception:
                    if attempt == 1:
                        raise

            p_score = float(precision_metric.score or 0.0)
            r_score = float(recall_metric.score or 0.0)
            is_pass = precision_metric.is_successful() and recall_metric.is_successful()

            precision_scores.append(p_score)
            recall_scores.append(r_score)
            scored += 1
            if is_pass:
                passed_queries += 1
            else:
                failed_queries += 1

            per_query_results.append({
                "query_id": qid,
                "source_book": source_book,
                "status": "scored",
                "precision": round(p_score, 4),
                "recall": round(r_score, 4),
                "chunks_returned": num_chunks,
                "passed": is_pass,
            })
            print(f"[{idx}/{total}] {qid}: P={p_score:.2f}, R={r_score:.2f}, Chunks={num_chunks} ({'PASS' if is_pass else 'FAIL'})")

        except Exception as err:
            errored += 1
            per_query_results.append({
                "query_id": qid,
                "source_book": source_book,
                "status": "errored",
                "error": str(err),
            })
            print(f"[{idx}/{total}] {qid}: ERROR: {err}")

    avg_p = (sum(precision_scores) / len(precision_scores)) if precision_scores else 0.0
    avg_r = (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0
    avg_chunks = (sum(chunk_counts) / len(chunk_counts)) if chunk_counts else 0.0

    report = {
        "total": total,
        "scored": scored,
        "errored": errored,
        "passed": passed_queries,
        "failed": failed_queries,
        "avg_precision": round(avg_p, 4),
        "avg_recall": round(avg_r, 4),
        "avg_chunks_returned": round(avg_chunks, 2),
        "queries": per_query_results,
    }

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 50)
    print("BASELINE RETRIEVER EVALUATION REPORT")
    print("=" * 50)
    print(f"Total:                {total}")
    print(f"Scored:               {scored}")
    print(f"Errored:              {errored}")
    print(f"Passed:               {passed_queries}")
    print(f"Failed:               {failed_queries}")
    print(f"Avg Precision:        {avg_p:.3f}")
    print(f"Avg Recall:           {avg_r:.3f}")
    print(f"Avg Chunks Returned:  {avg_chunks:.1f}")
    print(f"Saved:                {report_file}")
    print("=" * 50)


if __name__ == "__main__":
    run_baseline_eval()
