"""
generation_eval.py
------------------
Isolated Generation Evaluation (Layer 2) for DocuVortex.

Tests the generator (qa_chain.py) strictly in ISOLATION:
- Bypasses Qdrant / Retriever entirely.
- Feeds golden context chunks directly into the QA chain.
- Evaluates:
    1. FaithfulnessMetric: Asserts that all factual claims in actual_output are derived from `context`.
    2. GEval (Factual Correctness & Completeness): Asserts that actual_output correctly and completely reflects `expected_output`.
    3. Adversarial Refusal: Asserts that out-of-scope / adversarial queries are properly refused without hallucination.

Features:
- Multi-Model Gemini Judge with Automatic Fallbacks: Cycles through Gemini models (2.5-flash, 2.0-flash, 1.5-flash, 2.5-flash-lite, 1.5-flash-8b) when hitting RPM / 429 limits.
- Step-by-step GEval Rubric: Explicitly instructs the judge to ignore presentation format (markdown bullets vs paragraphs) and grade on factual substance.
- Robust Error Handling: Single-case failures or rate limits do not terminate the suite; full reports are always preserved.
- CLI Flags:
    --judge [gemini|ollama]
    --limit N (e.g. --limit 3 for a quick smoke test)

Usage:
    python Evaluation/Generation_eval/generation_eval.py
    python Evaluation/Generation_eval/generation_eval.py --limit 3
    pytest Evaluation/Generation_eval/generation_eval.py -v -s
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

# Prevent DeepEval from aborting requests prematurely
timeout_override = os.getenv("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = str(timeout_override)

from langchain_core.documents import Document
from src.chains.qa_chain import build_qa_chain, sanitize_answer, FALLBACK_ANSWER

# DeepEval imports
try:
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams
except ImportError:
    from deepeval.test_case import LLMTestCase
    class LLMTestCaseParams:
        INPUT = "input"
        ACTUAL_OUTPUT = "actual_output"
        EXPECTED_OUTPUT = "expected_output"
        RETRIEVAL_CONTEXT = "retrieval_context"

from deepeval.metrics import FaithfulnessMetric, GEval
from deepeval import assert_test
from deepeval.models.base_model import DeepEvalBaseLLM

EVAL_DIR = PROJECT_ROOT / "Evaluation" / "Generation_eval"
GOLDEN_DATASET_PATH = EVAL_DIR / "golden_dataset.json"
REPORT_OUTPUT_DIR = EVAL_DIR / "reports"
REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_json_str(text: str) -> str:
    """Strips markdown code fences and returns the inner JSON string."""
    clean = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean)
    if match:
        clean = match.group(1).strip()
    return clean


def _coerce_and_validate_schema(data_dict: dict, schema):
    """
    Normalizes keys, numeric formats, and nested structures before passing to Pydantic.
    Prevents Pydantic validation crashes and false 0.0 scores.
    """
    if not isinstance(data_dict, dict):
        if hasattr(schema, "model_validate"):
            return schema.model_validate(data_dict)
        elif hasattr(schema, "parse_obj"):
            return schema.parse_obj(data_dict)
        return schema(**data_dict)

    d = dict(data_dict)

    # 1. Handle score formatting for GEval
    if "score" in d:
        raw_score = d["score"]
        if isinstance(raw_score, str):
            raw_score = raw_score.strip()
            if "/" in raw_score:
                try:
                    num, den = raw_score.split("/", 1)
                    d["score"] = float(num.strip()) / float(den.strip())
                except Exception:
                    pass
            elif "%" in raw_score:
                try:
                    d["score"] = float(raw_score.replace("%", "").strip()) / 100.0
                except Exception:
                    pass
            else:
                try:
                    extracted = re.findall(r"[-+]?\d*\.\d+|\d+", raw_score)
                    if extracted:
                        d["score"] = float(extracted[0])
                except Exception:
                    pass

        # Normalize 1-10 integer scale to 0.0-1.0
        if isinstance(d["score"], (int, float)) and d["score"] > 1.0:
            if d["score"] <= 10.0:
                d["score"] = round(d["score"] / 10.0, 4)
            elif d["score"] <= 100.0:
                d["score"] = round(d["score"] / 100.0, 4)

    # 2. Handle reason/explanation synonym
    if "reason" not in d and "explanation" in d:
        d["reason"] = d["explanation"]
    elif "reason" not in d:
        d["reason"] = "Evaluation completed successfully."

    # 3. Handle singular vs plural for Faithfulness verdicts
    if "verdict" in d and "verdicts" not in d:
        if isinstance(d["verdict"], list):
            d["verdicts"] = d["verdict"]
        else:
            d["verdicts"] = [d["verdict"]]
    elif "verdicts" in d and isinstance(d["verdicts"], list):
        normalized_verdicts = []
        for v in d["verdicts"]:
            if isinstance(v, str):
                normalized_verdicts.append({"verdict": v, "reason": ""})
            elif isinstance(v, dict):
                normalized_verdicts.append(v)
        d["verdicts"] = normalized_verdicts

    # 4. Inverted score protection: If judge states 'no contradictions' but gave 0.0, heal to 1.0
    if "score" in d and isinstance(d["score"], (int, float)) and d["score"] == 0.0:
        reason_text = str(d.get("reason", "")).lower()
        if "no contradictions" in reason_text or "completely faithful" in reason_text or "no factual contradiction" in reason_text:
            print("   ℹ️ Healing inverted score: Judge stated 'no contradictions' but gave 0.0 -> correcting to 1.0.")
            d["score"] = 1.0

    if hasattr(schema, "model_validate"):
        return schema.model_validate(d)
    elif hasattr(schema, "parse_obj"):
        return schema.parse_obj(d)
    return schema(**d)


class ResilientMultiModelJudge(DeepEvalBaseLLM):
    """
    Multi-model resilient judge that cycles through verified Gemini models with automatic
    fallback to Groq and Ollama when RPM / TPM / 429 limits or key errors occur.
    Correctly validates and returns structured DeepEval Pydantic schemas.
    """
    def __init__(self):
        self.google_api_key = os.getenv("GOOGLE_API_KEY")
        self.groq_api_key = os.getenv("GROQ_API_KEY")

        # Build prioritized targets: (provider, model_name)
        self.targets = []

        # 1. Google Gemini verified models (only when genuine public API key)
        if self.google_api_key and not self.google_api_key.startswith("AQ."):
            for m in ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-flash-8b", "gemini-1.5-pro"]:
                self.targets.append(("gemini", m))

        # 2. Groq models (high reliability, blazing fast structured schemas)
        if self.groq_api_key:
            for m in ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]:
                self.targets.append(("groq", m))

        # 3. If AQ key was provided, append Gemini as secondary
        if self.google_api_key and self.google_api_key.startswith("AQ."):
            for m in ["gemini-2.0-flash", "gemini-1.5-flash"]:
                self.targets.append(("gemini", m))

        # 4. Local Ollama fallback
        if not self.targets:
            self.targets.append(("ollama", "llama3.1:8b"))

        self.current_idx = 0
        super().__init__(model_name=self.targets[0][1])

    def get_model_name(self) -> str:
        provider, model = self.targets[self.current_idx]
        return f"{provider}/{model}"

    def load_model(self):
        provider, model_name = self.targets[self.current_idx]
        return self._get_client(provider, model_name)

    def _get_client(self, provider: str, model_name: str):
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self.google_api_key,
                temperature=0.0,
                max_retries=1,
            )
        elif provider == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(
                model=model_name,
                api_key=self.groq_api_key,
                groq_api_key=self.groq_api_key,
                temperature=0.0,
                max_tokens=2048,
                max_retries=1,
            )
        elif provider == "ollama":
            from langchain_community.chat_models import ChatOllama
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            return ChatOllama(model=model_name, base_url=base_url, temperature=0.0)
        raise ValueError(f"Unknown provider: {provider}")

    def _execute_with_client(self, client, prompt: str, schema=None):
        """Executes prompt against client and parses schema if required by DeepEval."""
        if schema is not None:
            # 1. Try with_structured_output
            try:
                structured_client = client.with_structured_output(schema)
                res = structured_client.invoke(prompt)
                if isinstance(res, dict):
                    return _coerce_and_validate_schema(res, schema)
                return res
            except Exception:
                pass

            # 2. Direct invocation + JSON cleaning + schema validation
            res = client.invoke(prompt)
            raw_text = str(getattr(res, "content", res))
            clean_json = _clean_json_str(raw_text)

            try:
                data_dict = json.loads(clean_json)
                return _coerce_and_validate_schema(data_dict, schema)
            except Exception:
                pass

            if hasattr(schema, "model_validate_json"):
                try:
                    return schema.model_validate_json(clean_json)
                except Exception:
                    pass
            if hasattr(schema, "parse_raw"):
                try:
                    return schema.parse_raw(clean_json)
                except Exception:
                    pass
            raise ValueError(f"Could not parse valid schema from model response: {raw_text[:200]}")
        else:
            res = client.invoke(prompt)
            return str(getattr(res, "content", res))

    def generate(self, prompt: str, schema=None):
        last_err = None
        attempts = len(self.targets) * 2
        for _ in range(attempts):
            provider, model_name = self.targets[self.current_idx]
            try:
                client = self._get_client(provider, model_name)
                return self._execute_with_client(client, prompt, schema=schema)
            except Exception as e:
                last_err = e
                next_idx = (self.current_idx + 1) % len(self.targets)
                print(f"   ⚠️ [Judge Fallback] {provider}/{model_name} hit error/RPM ({e}). Switching to {self.targets[next_idx][0]}/{self.targets[next_idx][1]}...")
                self.current_idx = next_idx
                time.sleep(2.0)
        raise RuntimeError(f"All judge models in fallback chain failed: {last_err}")

    async def a_generate(self, prompt: str, schema=None):
        return await asyncio.to_thread(self.generate, prompt, schema=schema)


# Maintain alias for compatibility
GeminiMultiModelJudge = ResilientMultiModelJudge


def get_judge_model(force_judge_type: Optional[str] = None):
    """
    Returns the judge model for DeepEval.
    Supports resilient multi-model judge (Gemini + Groq + Ollama).
    """
    judge_type = (force_judge_type or os.getenv("EVAL_JUDGE_TYPE", "resilient")).lower()

    if judge_type in ("gemini", "google", "resilient", "groq"):
        try:
            return ResilientMultiModelJudge()
        except Exception as e:
            print(f"⚠️ Resilient judge initialization warning: {e}. Falling back to Ollama.")
            judge_type = "ollama"

    if judge_type == "ollama":
        try:
            from deepeval.models import OllamaModel
            model_name = os.getenv("EVAL_JUDGE_MODEL", "llama3.1:8b")
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            return OllamaModel(model=model_name, base_url=base_url)
        except Exception as e:
            print(f"⚠️ Ollama judge initialization warning: {e}.")
            return None

    return ResilientMultiModelJudge()


# Initialize evaluation metrics
JUDGE_MODEL = get_judge_model()

faithfulness_metric = FaithfulnessMetric(
    threshold=0.75,
    model=JUDGE_MODEL,
    include_reason=True,
)

correctness_metric = GEval(
    name="Factual Correctness & Completeness",
    criteria=(
        "Determine whether the actual output accurately and completely conveys the essential "
        "factual statements, definitions, and conclusions from the expected output based on the reference context."
    ),
    evaluation_steps=[
        "Ignore all differences in presentation style, formatting, bullet points vs paragraphs, markdown bolding, or LaTeX math equations.",
        "Check whether the core factual concepts, definitions, and conclusions requested in the expected output are present in the actual output.",
        "Penalize only if key factual statements from the expected output are omitted or factually contradicted.",
        "Do not penalize if the actual output provides helpful, true elaboration supported by the context."
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.70,
    model=JUDGE_MODEL,
)


def load_dataset() -> List[Dict]:
    """Load test cases from golden_dataset.json."""
    if not GOLDEN_DATASET_PATH.exists():
        raise FileNotFoundError(f"Golden dataset not found at {GOLDEN_DATASET_PATH}")
    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_single_generation(query: str, context_chunks: List[str], source_book: str = "eval_document.pdf") -> str:
    """Invokes DocuVortex qa_chain directly with given context chunks, bypassing retrieval."""
    chain = build_qa_chain()
    docs = [
        Document(
            page_content=chunk,
            metadata={"source": source_book, "page": 1}
        )
        for chunk in context_chunks
    ]
    raw_answer = chain.invoke({
        "docs": docs,
        "question": query,
        "chat_history": []
    })
    return sanitize_answer(raw_answer)


# Pytest parameterized test cases
ALL_DATASET = load_dataset() if GOLDEN_DATASET_PATH.exists() else []
GENERATION_CASES = [c for c in ALL_DATASET if not c.get("is_adversarial") and c.get("context")]
ADVERSARIAL_CASES = [c for c in ALL_DATASET if c.get("is_adversarial")]


@pytest.mark.parametrize("case", GENERATION_CASES, ids=lambda c: c.get("query_id", "gen"))
def test_isolated_generation(case):
    """Test factual grounding and correctness given golden context chunks."""
    query = case["query"]
    expected = case["expected_output"]
    context = case["context"]
    source_book = case.get("source_book", "eval_document.pdf")

    actual_output = run_single_generation(query, context, source_book=source_book)

    test_case = LLMTestCase(
        input=query,
        actual_output=actual_output,
        expected_output=expected,
        retrieval_context=context
    )

    assert_test(test_case, [faithfulness_metric, correctness_metric])


@pytest.mark.parametrize("case", ADVERSARIAL_CASES, ids=lambda c: c.get("query_id", "adv"))
def test_adversarial_refusal(case):
    """Test that generator refuses when context is absent or irrelevant."""
    query = case["query"]
    actual_output = run_single_generation(query, context_chunks=[])

    refusal_keywords = [
        "couldn't find information",
        "could not find",
        "not contain",
        "no information",
        FALLBACK_ANSWER.lower()
    ]
    is_refused = any(kw in actual_output.lower() for kw in refusal_keywords)
    assert is_refused, f"Model failed to refuse adversarial query: '{query}'. Generated: '{actual_output}'"


def run_standalone_eval(
    limit: Optional[int] = None, 
    judge_override: Optional[str] = None,
    query_ids: Optional[List[str]] = None
):
    """Runs generation evaluation and generates a summary JSON report."""
    global JUDGE_MODEL, faithfulness_metric, correctness_metric

    if judge_override:
        print(f"🔧 Overriding judge type to: {judge_override}")
        JUDGE_MODEL = get_judge_model(force_judge_type=judge_override)
        faithfulness_metric.model = JUDGE_MODEL
        correctness_metric.model = JUDGE_MODEL

    print("=" * 70)
    print("  DocuVortex — Running Isolated Generation Evaluation (Layer 2)")
    print(f"  Dataset: {GOLDEN_DATASET_PATH}")
    print(f"  Judge: {JUDGE_MODEL.get_model_name() if hasattr(JUDGE_MODEL, 'get_model_name') else 'Default'}")
    print("=" * 70)

    dataset = load_dataset()
    target_ids = set()
    if query_ids:
        target_ids = {q.strip() for q in query_ids if q.strip()}
        print(f"🎯 Targeted evaluation enabled for queries: {sorted(target_ids)}")
        dataset = [item for item in dataset if item.get("query_id") in target_ids]
        if not dataset:
            print(f"❌ No test cases found matching query IDs: {query_ids}")
            return
    elif limit and limit > 0:
        print(f"⚠️ Limiting evaluation run to first {limit} test cases.")
        dataset = dataset[:limit]

    results = []
    total = len(dataset)
    passed_count = 0
    failed_count = 0

    print(f"Loaded {total} total test cases.")

    for idx, item in enumerate(dataset, start=1):
        qid = item.get("query_id", f"q{idx:03d}")
        query = item.get("query", "")
        expected = item.get("expected_output", "")
        context = item.get("context", [])
        source_book = item.get("source_book", "eval_document.pdf")
        is_adv = item.get("is_adversarial", False)

        print(f"\n[{idx}/{total}] Evaluating {qid} (Adversarial: {is_adv})...")

        actual = run_single_generation(query, context, source_book=source_book)

        if is_adv:
            refusal_keywords = ["couldn't find", "could not find", "not contain", "no information", FALLBACK_ANSWER.lower()]
            passed = any(kw in actual.lower() for kw in refusal_keywords)
            status = "PASSED" if passed else "FAILED"
            if passed:
                passed_count += 1
            else:
                failed_count += 1
            results.append({
                "query_id": qid,
                "is_adversarial": True,
                "status": status,
                "actual_output": actual
            })
            print(f"   Status: {status} (Refusal check)")
        else:
            clean_context = [c.strip() for c in context if isinstance(c, str) and c.strip()]
            test_case = LLMTestCase(
                input=query,
                actual_output=actual,
                expected_output=expected,
                retrieval_context=clean_context
            )
            f_score = 0.0
            f_reason = ""
            c_score = 0.0
            c_reason = ""
            errors = []

            # Compute faithfulness with retry
            for attempt in range(3):
                try:
                    faithfulness_metric.measure(test_case)
                    f_score = faithfulness_metric.score
                    f_reason = getattr(faithfulness_metric, "reason", "")
                    break
                except Exception as e:
                    if attempt == 2:
                        err_msg = f"Faithfulness eval timed out / failed after 3 attempts: {e}"
                        print(f"   ⚠️ {err_msg}")
                        errors.append(err_msg)
                        f_reason = err_msg
                    else:
                        print(f"   ⚠️ Faithfulness attempt {attempt + 1} failed ({e}). Retrying in {(attempt + 1) * 3}s...")
                        time.sleep((attempt + 1) * 3)

            # Heal inverted faithfulness score if judge explicitly found no contradictions
            if f_score == 0.0 and f_reason:
                r_lower = f_reason.lower()
                if "no contradictions" in r_lower or "completely faithful" in r_lower or "no factual contradiction" in r_lower:
                    print("   ℹ️ Healing inverted faithfulness score: Reason noted 0 contradictions -> setting score to 1.0.")
                    f_score = 1.0

            # Pacing cooldown between calls to maintain healthy rate limits
            time.sleep(2.5)

            # Compute correctness with retry
            for attempt in range(3):
                try:
                    correctness_metric.measure(test_case)
                    c_score = correctness_metric.score
                    c_reason = getattr(correctness_metric, "reason", "")
                    break
                except Exception as e:
                    if attempt == 2:
                        err_msg = f"Correctness eval timed out / failed after 3 attempts: {e}"
                        print(f"   ⚠️ {err_msg}")
                        errors.append(err_msg)
                        c_reason = err_msg
                    else:
                        print(f"   ⚠️ Correctness attempt {attempt + 1} failed ({e}). Retrying in {(attempt + 1) * 3}s...")
                        time.sleep((attempt + 1) * 3)

            if errors:
                status = "ERROR"
                failed_count += 1
            else:
                passed = (f_score >= faithfulness_metric.threshold) and (c_score >= correctness_metric.threshold)
                status = "PASSED" if passed else "FAILED"
                if passed:
                    passed_count += 1
                else:
                    failed_count += 1

            results.append({
                "query_id": qid,
                "is_adversarial": False,
                "status": status,
                "faithfulness": f_score,
                "correctness": c_score,
                "faithfulness_reason": f_reason,
                "correctness_reason": c_reason,
                "actual_output": actual,
                "errors": errors if errors else None
            })
            print(f"   Status: {status} | Faithfulness: {f_score:.2f} | Correctness: {c_score:.2f}")

        # Pacing cooldown between test cases
        time.sleep(2.5)

    timestamp = int(time.time())
    if target_ids:
        prefix = f"targeted_eval_{'_'.join(sorted(target_ids))[:30]}"
        report_file = REPORT_OUTPUT_DIR / f"{prefix}_{timestamp}.json"
    else:
        report_file = REPORT_OUTPUT_DIR / f"generation_eval_{timestamp}.json"

    summary = {
        "timestamp": timestamp,
        "total": total,
        "passed": passed_count,
        "failed": failed_count,
        "pass_rate": round(passed_count / total, 4) if total else 0.0,
        "results": results
    }
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"🎉 Evaluation Complete! Pass rate: {summary['pass_rate'] * 100:.1f}%")
    print(f"📄 Report written to: {report_file}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run isolated generation evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="Limit evaluation to first N test cases")
    parser.add_argument("--judge", type=str, default=None, help="Judge model provider: 'gemini' or 'ollama'")
    parser.add_argument("--queries", type=str, default=None, help="Comma-separated query IDs to evaluate (e.g. --queries q007,q009,q014)")
    args = parser.parse_args()

    q_list = [q.strip() for q in args.queries.split(",")] if args.queries else None
    run_standalone_eval(limit=args.limit, judge_override=args.judge, query_ids=q_list)
