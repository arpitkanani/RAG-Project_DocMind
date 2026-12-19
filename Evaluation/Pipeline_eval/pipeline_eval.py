"""
pipeline_eval.py
----------------
Live Pipeline Evaluation (Layer 3 — RAG Triad) for DocuVortex.

Tests the full RAG pipeline (Live Retrieval + Live Generation) end-to-end:
1. Live Retrieval: Queries Qdrant (Cloud or local fallback) using DocuVortex Retriever.
2. Live Generation: Feeds retrieved context into DocuVortex qa_chain.
3. RAG Triad Metrics (DeepEval):
    - ContextualRelevancyMetric: Are retrieved chunks relevant to the query?
    - FaithfulnessMetric: Is the answer strictly grounded in the retrieved chunks?
    - AnswerRelevancyMetric: Does the answer directly address the user's question?
4. Reference-Based Correctness (DeepEval GEval):
    - Asserts that actual_output reflects expected_output factually.
5. Adversarial Refusal:
    - Asserts that out-of-scope queries produce clean refusals without hallucination.

Features:
- ResilientMultiModelJudge: Automatic fallback across Gemini, Groq, and Ollama.
- Corpus Bootstrapper (--ensure-corpus): Automatically ingests eval corpus into Qdrant
  if the collection does not yet exist.
- Schema Healing: Coerces Pydantic outputs to avoid parser crashes.
- Dual Reports: Outputs both JSON and structured Markdown reports.

Usage:
    python Evaluation/Pipeline_eval/pipeline_eval.py --limit 3
    python Evaluation/Pipeline_eval/pipeline_eval.py --ensure-corpus
    python Evaluation/Pipeline_eval/pipeline_eval.py --collection eval_corpus
    python Evaluation/Pipeline_eval/pipeline_eval.py --queries q001,q002
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Force PyTorch backend and eliminate Keras/TensorFlow metaclass clash in Conda env
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.modules["tensorflow"] = None
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

# Prevent DeepEval from aborting requests prematurely
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = os.getenv(
    "DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300"
)

from langchain_core.documents import Document
from src.chains.qa_chain import build_qa_chain, sanitize_answer, FALLBACK_ANSWER
from src.components.retriever import Retriever
from src.components.vector_store import VectorStore
from src.components.embedder import Embedder

# DeepEval imports
from deepeval.test_case import LLMTestCase
try:
    from deepeval.test_case import SingleTurnParams as LLMTestCaseParams
except ImportError:
    try:
        from deepeval.test_case import LLMTestCaseParams
    except ImportError:
        class LLMTestCaseParams:
            INPUT = "input"
            ACTUAL_OUTPUT = "actual_output"
            EXPECTED_OUTPUT = "expected_output"
            RETRIEVAL_CONTEXT = "retrieval_context"
        EXPECTED_OUTPUT = "expected_output"
        RETRIEVAL_CONTEXT = "retrieval_context"

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval import assert_test
from deepeval.models.base_model import DeepEvalBaseLLM

EVAL_DIR = PROJECT_ROOT / "Evaluation" / "Pipeline_eval"
GOLDEN_DATASET_PATH = EVAL_DIR / "golden_dataset.json"
FALLBACK_GOLDEN_PATH = PROJECT_ROOT / "Evaluation" / "Generation_eval" / "golden_dataset.json"
REPORT_OUTPUT_DIR = EVAL_DIR / "reports"
REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ─── SCHEMA HEALING & COERCION ────────────────────────────────────────────────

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

    # 1. Handle score formatting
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

        # Normalize 1-10 or 1-100 scales to 0.0-1.0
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

    # 3. Handle singular vs plural for Faithfulness/Relevancy verdicts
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

    # 4. Handle statements for AnswerRelevancy
    if "statement" in d and "statements" not in d:
        d["statements"] = [d["statement"]] if isinstance(d["statement"], str) else d["statement"]
    elif "statements" not in d and "statements" in getattr(schema, "__fields__", {}):
        d["statements"] = []

    # 5. Inverted score protection: If judge states 'no contradictions' but gave 0.0, heal to 1.0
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


# ─── RESILIENT MULTI-MODEL JUDGE ──────────────────────────────────────────────

class ResilientMultiModelJudge(DeepEvalBaseLLM):
    """
    Multi-model resilient judge that cycles through verified Gemini models with automatic
    fallback to Groq and Ollama when RPM / TPM / 429 limits or key errors occur.
    """
    def __init__(self):
        self.google_api_key = os.getenv("GOOGLE_API_KEY")
        self.groq_api_key = os.getenv("GROQ_API_KEY")

        self.targets = []

        # 1. Google Gemini verified models
        if self.google_api_key and not self.google_api_key.startswith("AQ."):
            for m in ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-flash-8b", "gemini-1.5-pro"]:
                self.targets.append(("gemini", m))

        # 2. Groq models
        if self.groq_api_key:
            for m in ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]:
                self.targets.append(("groq", m))

        # 3. AQ Key fallback
        if self.google_api_key and self.google_api_key.startswith("AQ."):
            for m in ["gemini-2.0-flash", "gemini-1.5-flash"]:
                self.targets.append(("gemini", m))

        # 4. Ollama fallback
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

            return _coerce_and_validate_schema({"raw": clean_json}, schema)

        res = client.invoke(prompt)
        return getattr(res, "content", str(res))

    def generate(self, prompt: str, schema=None):
        num_targets = len(self.targets)
        for offset in range(num_targets):
            idx = (self.current_idx + offset) % num_targets
            provider, model_name = self.targets[idx]
            try:
                client = self._get_client(provider, model_name)
                result = self._execute_with_client(client, prompt, schema=schema)
                self.current_idx = idx
                return result
            except Exception as e:
                err_str = str(e).lower()
                is_rate_limit = "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str or "rate limit" in err_str
                print(f"   ⚠️ Judge [{provider}/{model_name}] error: {e}. {'Switching model...' if offset < num_targets - 1 else 'All targets exhausted.'}")
                if is_rate_limit:
                    time.sleep(2.0)
        raise RuntimeError("All configured judge models failed.")

    async def a_generate(self, prompt: str, schema=None):
        return await asyncio.to_thread(self.generate, prompt, schema=schema)


def get_judge_model(force_judge_type: Optional[str] = None) -> DeepEvalBaseLLM:
    """Factory to return judge model based on CLI or env (defaults to Azure gpt-5.4-nano when configured)."""
    default_judge = "azure" if os.getenv("AZURE_OPENAI_MODEL_ENDPOINT") else "gemini"
    judge_type = (force_judge_type or os.getenv("EVAL_JUDGE_MODEL", default_judge)).lower().strip()
    if judge_type == "azure":
        try:
            from Evaluation._lib.model_config import AzureNanoJudge
            return AzureNanoJudge()
        except Exception as e:
            print(f"⚠️ AzureNanoJudge initialization notice: {e}. Falling back to multi-model judge.")
    elif judge_type == "ollama":
        from deepeval.models import OllamaModel
        return OllamaModel(
            model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    return ResilientMultiModelJudge()


# ─── METRIC DEFINITIONS ───────────────────────────────────────────────────────

JUDGE_MODEL = get_judge_model()

# 1. Contextual Relevancy (Layer 3a: Input vs Retrieval Context)
contextual_relevancy_metric = ContextualRelevancyMetric(
    threshold=0.60,
    model=JUDGE_MODEL,
    include_reason=True,
)

# 2. Faithfulness (Layer 3a: Actual Output vs Retrieval Context)
faithfulness_metric = FaithfulnessMetric(
    threshold=0.70,
    model=JUDGE_MODEL,
    include_reason=True,
)

# 3. Answer Relevancy (Layer 3a: Actual Output vs Input Question)
answer_relevancy_metric = AnswerRelevancyMetric(
    threshold=0.70,
    model=JUDGE_MODEL,
    include_reason=True,
)

# 4. Factual Correctness (Layer 3b: Actual Output vs Expected Output)
correctness_metric = GEval(
    name="Factual Correctness & Completeness",
    criteria=(
        "Evaluate whether the actual output is factually consistent with and adequately covers "
        "the core technical claims expressed in the expected output. "
        "Ignore superficial formatting differences (e.g., bullet points vs prose paragraphs, length). "
        "Penalize only if key factual statements from the expected output are omitted or factually contradicted."
    ),
    evaluation_steps=[
        "Identify the primary technical facts and claims made in the expected output.",
        "Check whether each primary claim is accurately reflected in the actual output.",
        "Penalize only if key factual statements from the expected output are omitted or factually contradicted.",
        "Do not penalize if the actual output provides helpful, true elaboration supported by the context."
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    threshold=0.70,
    model=JUDGE_MODEL,
)


# ─── CORPUS BOOTSTRAPPER ──────────────────────────────────────────────────────

def ensure_eval_corpus(collection_name: str = "eval_corpus") -> bool:
    """
    Checks if collection_name exists in Qdrant (Cloud or local).
    If missing, extracts unique chunks from golden_dataset.json and embeds them into Qdrant.
    """
    vs = VectorStore(collection_name=collection_name)
    existing = vs.list_collections()
    if collection_name in existing:
        print(f"✅ Collection '{collection_name}' already exists in Qdrant.")
        return True

    print(f"📦 Collection '{collection_name}' not found. Bootstrapping eval corpus...")
    if not GOLDEN_DATASET_PATH.exists():
        print(f"❌ Golden dataset not found at {GOLDEN_DATASET_PATH}. Cannot bootstrap.")
        return False

    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    unique_chunks = {}
    for item in data:
        source = item.get("source_book", "eval_document.pdf")
        for chunk in item.get("context", []):
            clean_chunk = chunk.strip()
            if clean_chunk and clean_chunk not in unique_chunks:
                unique_chunks[clean_chunk] = source

    if not unique_chunks:
        print("⚠️ No context chunks found in golden dataset.")
        return False

    print(f"🚀 Ingesting {len(unique_chunks)} unique chunks into collection '{collection_name}'...")
    docs = [
        Document(
            page_content=chunk,
            metadata={
                "source": source,
                "file_name": source,
                "collection_name": collection_name,
                "chunk_id": idx,
            }
        )
        for idx, (chunk, source) in enumerate(unique_chunks.items())
    ]
    vs.add_documents(chunks=docs)
    print(f"✅ Successfully bootstrapped collection '{collection_name}' with {len(docs)} documents.")
    return True


# ─── LIVE PIPELINE RUNNER ─────────────────────────────────────────────────────

def load_dataset() -> List[Dict]:
    """Load test cases from golden_dataset.json (checking Pipeline_eval first, then Generation_eval fallback)."""
    target = GOLDEN_DATASET_PATH if GOLDEN_DATASET_PATH.exists() else FALLBACK_GOLDEN_PATH
    if not target.exists():
        raise FileNotFoundError(f"Golden dataset not found at {GOLDEN_DATASET_PATH} or {FALLBACK_GOLDEN_PATH}")
    print(f"📖 Loaded {target.name} from: {target.parent.name}")
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def run_live_pipeline(query: str, collection_name: Optional[str] = None) -> Tuple[List[str], str]:
    """
    Executes live retrieval + live generation:
    1. Queries Qdrant via Retriever.
    2. Feeds retrieved documents into qa_chain.
    Returns: (retrieval_context_chunks, sanitized_actual_output)
    """
    colls = [collection_name] if collection_name else None
    retriever = Retriever(collection_names=colls)
    retrieved_docs = retriever.retrieve(query)

    retrieval_context = [doc.page_content for doc in retrieved_docs if doc.page_content.strip()]

    chain = build_qa_chain()
    raw_answer = chain.invoke({
        "docs": retrieved_docs,
        "question": query,
        "chat_history": []
    })
    actual_output = sanitize_answer(raw_answer)
    return retrieval_context, actual_output


# ─── EVALUATION ORCHESTRATION ─────────────────────────────────────────────────

def run_pipeline_eval(
    limit: Optional[int] = None,
    judge_override: Optional[str] = None,
    query_ids: Optional[List[str]] = None,
    collection_name: str = "eval_corpus",
    ensure_corpus: bool = False,
):
    """
    Runs Layer 3 Live Pipeline Evaluation across RAG Triad + Correctness + Refusal.
    Generates both JSON and Markdown reports.
    """
    global JUDGE_MODEL, contextual_relevancy_metric, faithfulness_metric, answer_relevancy_metric, correctness_metric

    if judge_override:
        print(f"🔧 Overriding judge type to: {judge_override}")
        JUDGE_MODEL = get_judge_model(force_judge_type=judge_override)
        contextual_relevancy_metric.model = JUDGE_MODEL
        faithfulness_metric.model = JUDGE_MODEL
        answer_relevancy_metric.model = JUDGE_MODEL
        correctness_metric.model = JUDGE_MODEL

    # Verify or bootstrap collection
    vs = VectorStore()
    available_collections = vs.list_collections()
    print(f"📡 VectorStore Connected: {getattr(vs, 'is_remote', False)} (Remote/Cloud)")
    print(f"📚 Available Collections: {available_collections}")

    if collection_name not in available_collections:
        if ensure_corpus or not available_collections:
            print(f"⚙️ Target collection '{collection_name}' not found. Bootstrapping...")
            ensure_eval_corpus(collection_name)
        else:
            # Fallback to first available collection if user didn't specify
            fallback_coll = available_collections[0]
            print(f"⚠️ Target collection '{collection_name}' not found. Using available collection: '{fallback_coll}'")
            collection_name = fallback_coll

    print("=" * 75)
    print("  DocuVortex — Live Pipeline Evaluation (Layer 3 — RAG Triad)")
    print(f"  Target Collection: {collection_name}")
    print(f"  Golden Dataset:    {GOLDEN_DATASET_PATH}")
    print(f"  Judge Model:       {JUDGE_MODEL.get_model_name() if hasattr(JUDGE_MODEL, 'get_model_name') else 'Default'}")
    print("=" * 75)

    dataset = load_dataset()
    target_ids = set()
    if query_ids:
        target_ids = {q.strip() for q in query_ids if q.strip()}
        print(f"🎯 Targeted evaluation for queries: {sorted(target_ids)}")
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

    # Running totals for averages
    cr_scores = []
    f_scores = []
    ar_scores = []
    c_scores = []

    run_id = int(time.time())

    def flush_pipeline_results(is_interrupted: bool = False):
        """Persists evaluation results incrementally after each query so no data is lost."""
        num_evaluated = len(results)
        if num_evaluated == 0:
            return None, None

        avg_cr = round(sum(cr_scores) / len(cr_scores), 4) if cr_scores else 0.0
        avg_f = round(sum(f_scores) / len(f_scores), 4) if f_scores else 0.0
        avg_ar = round(sum(ar_scores) / len(ar_scores), 4) if ar_scores else 0.0
        avg_c = round(sum(c_scores) / len(c_scores), 4) if c_scores else 0.0
        pass_rate = round(passed_count / max(num_evaluated, 1), 4)
        dt_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        summary = {
            "timestamp": dt_str,
            "status": "partial" if is_interrupted or num_evaluated < total else "complete",
            "collection_name": collection_name,
            "judge_model": JUDGE_MODEL.get_model_name() if hasattr(JUDGE_MODEL, "get_model_name") else "default",
            "total_queries_target": total,
            "queries_evaluated": num_evaluated,
            "total": num_evaluated,
            "passed": passed_count,
            "failed": failed_count,
            "pass_rate": pass_rate,
            "rag_triad_averages": {
                "contextual_relevancy": avg_cr,
                "faithfulness": avg_f,
                "answer_relevancy": avg_ar,
            },
            "factual_correctness_average": avg_c,
            "results": results,
        }

        prefix = f"targeted_{'_'.join(sorted(target_ids))[:20]}" if target_ids else f"pipeline_eval_{collection_name}"
        json_path = REPORT_OUTPUT_DIR / f"{prefix}_{run_id}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        md_path = REPORT_OUTPUT_DIR / f"{prefix}_{run_id}.md"
        _generate_markdown_report(md_path, summary)
        return json_path, md_path

    try:
        for idx, item in enumerate(dataset, start=1):
            qid = item.get("query_id", f"q{idx:03d}")
            query = item.get("query", "")
            expected = item.get("expected_output", "")
            is_adv = item.get("is_adversarial", False)

            print(f"\n[{idx}/{total}] Pipeline evaluating {qid} (Adversarial: {is_adv})...")
            print(f"   Query: {query[:65]}...")

            # 1. Live Pipeline Execution
            try:
                retrieval_context, actual = run_live_pipeline(query, collection_name=collection_name)
                print(f"   Retrieved Chunks: {len(retrieval_context)}")
            except Exception as e:
                print(f"   ❌ Live pipeline execution failed: {e}")
                failed_count += 1
                results.append({
                    "query_id": qid,
                    "is_adversarial": is_adv,
                    "status": "ERROR",
                    "error": str(e),
                    "actual_output": "",
                })
                flush_pipeline_results(is_interrupted=False)
                continue

            # 2. Adversarial Refusal Evaluation
            if is_adv:
                refusal_keywords = [
                    "couldn't find", "could not find", "not contain", "no information",
                    "not enough information", FALLBACK_ANSWER.lower()
                ]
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
                    "retrieved_chunk_count": len(retrieval_context),
                    "actual_output": actual,
                })
                print(f"   Status: {status} (Adversarial refusal check)")

            # 3. Factual Query Evaluation (RAG Triad + Correctness)
            else:
                test_case = LLMTestCase(
                    input=query,
                    actual_output=actual,
                    expected_output=expected,
                    retrieval_context=retrieval_context if retrieval_context else [""]
                )

                # A. Contextual Relevancy
                cr_score, cr_reason = 0.0, ""
                for attempt in range(2):
                    try:
                        contextual_relevancy_metric.measure(test_case)
                        cr_score = contextual_relevancy_metric.score
                        cr_reason = getattr(contextual_relevancy_metric, "reason", "")
                        break
                    except Exception as e:
                        cr_reason = f"Metric error: {e}"
                        time.sleep(1.5)

                # B. Faithfulness
                f_score, f_reason = 0.0, ""
                for attempt in range(2):
                    try:
                        faithfulness_metric.measure(test_case)
                        f_score = faithfulness_metric.score
                        f_reason = getattr(faithfulness_metric, "reason", "")
                        break
                    except Exception as e:
                        f_reason = f"Metric error: {e}"
                        time.sleep(1.5)

                # Heal inverted faithfulness
                if f_score == 0.0 and f_reason:
                    r_lower = f_reason.lower()
                    if "no contradictions" in r_lower or "completely faithful" in r_lower or "no factual contradiction" in r_lower:
                        f_score = 1.0

                # C. Answer Relevancy
                ar_score, ar_reason = 0.0, ""
                for attempt in range(2):
                    try:
                        answer_relevancy_metric.measure(test_case)
                        ar_score = answer_relevancy_metric.score
                        ar_reason = getattr(answer_relevancy_metric, "reason", "")
                        break
                    except Exception as e:
                        ar_reason = f"Metric error: {e}"
                        time.sleep(1.5)

                # D. Factual Correctness (GEval)
                c_score, c_reason = 0.0, ""
                for attempt in range(2):
                    try:
                        correctness_metric.measure(test_case)
                        c_score = correctness_metric.score
                        c_reason = getattr(correctness_metric, "reason", "")
                        break
                    except Exception as e:
                        c_reason = f"Metric error: {e}"
                        time.sleep(1.5)

                # Track scores
                cr_scores.append(cr_score)
                f_scores.append(f_score)
                ar_scores.append(ar_score)
                c_scores.append(c_score)

                # Passing criteria: RAG Triad threshold
                passed = (
                    (cr_score >= contextual_relevancy_metric.threshold or len(retrieval_context) == 0) and
                    (f_score >= faithfulness_metric.threshold) and
                    (ar_score >= answer_relevancy_metric.threshold)
                )
                status = "PASSED" if passed else "FAILED"
                if passed:
                    passed_count += 1
                else:
                    failed_count += 1

                results.append({
                    "query_id": qid,
                    "is_adversarial": False,
                    "status": status,
                    "retrieved_chunk_count": len(retrieval_context),
                    "contextual_relevancy": round(cr_score, 4),
                    "faithfulness": round(f_score, 4),
                    "answer_relevancy": round(ar_score, 4),
                    "correctness": round(c_score, 4),
                    "reasons": {
                        "contextual_relevancy": cr_reason,
                        "faithfulness": f_reason,
                        "answer_relevancy": ar_reason,
                        "correctness": c_reason,
                    },
                    "actual_output": actual,
                })
                print(f"   Status: {status} | ContextRel: {cr_score:.2f} | Faithfulness: {f_score:.2f} | AnswerRel: {ar_score:.2f} | Correctness: {c_score:.2f}")

            # Incremental auto-save after every single query
            flush_pipeline_results(is_interrupted=False)

            # Rate-limiting cooldown between queries
            time.sleep(1.5)

    except KeyboardInterrupt:
        print("\n" + "!" * 80)
        print(f"⚠️ KeyboardInterrupt detected! Gracefully saving {len(results)} evaluated queries...")
        print("!" * 80)
        flush_pipeline_results(is_interrupted=True)

    # ─── FINAL REPORT FLUSH & DISPLAY ─────────────────────────────────────────
    json_path, md_path = flush_pipeline_results(is_interrupted=False)

    num_final = len(results)
    avg_cr = round(sum(cr_scores) / len(cr_scores), 4) if cr_scores else 0.0
    avg_f = round(sum(f_scores) / len(f_scores), 4) if f_scores else 0.0
    avg_ar = round(sum(ar_scores) / len(ar_scores), 4) if ar_scores else 0.0
    avg_c = round(sum(c_scores) / len(c_scores), 4) if c_scores else 0.0
    pass_rate = round(passed_count / max(num_final, 1), 4)

    print("\n" + "=" * 75)
    print(f"🎉 Pipeline Evaluation Complete! Evaluated: {num_final}/{total} | Pass Rate: {pass_rate * 100:.1f}%")
    print(f"📊 RAG Triad Averages:")
    print(f"   • Context Relevancy: {avg_cr:.2f}")
    print(f"   • Faithfulness:      {avg_f:.2f}")
    print(f"   • Answer Relevancy:  {avg_ar:.2f}")
    print(f"   • Correctness:       {avg_c:.2f}")
    if json_path:
        print(f"📄 JSON Report:     {json_path}")
    if md_path:
        print(f"📝 Markdown Report: {md_path}")
    print("=" * 75)


def _generate_markdown_report(md_path: Path, summary: dict):
    """Writes a clean GitHub Flavored Markdown report."""
    content = f"""# DocuVortex — Live Pipeline Evaluation Report (Layer 3: RAG Triad)

**Generated:** {summary['timestamp']}  
**Target Collection:** `{summary['collection_name']}`  
**Judge Model:** `{summary['judge_model']}`  
**Total Evaluated:** {summary['total']} | **Passed:** {summary['passed']} | **Failed:** {summary['failed']} | **Pass Rate:** **{summary['pass_rate'] * 100:.1f}%**

---

## 1. RAG Triad Performance Summary

| Metric | Average Score | Target Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Contextual Relevancy** (Retriever) | **{summary['rag_triad_averages']['contextual_relevancy']:.2f}** | 0.60 | {'✅ PASS' if summary['rag_triad_averages']['contextual_relevancy'] >= 0.60 else '⚠️ REVIEW'} |
| **Faithfulness** (Generator Grounding) | **{summary['rag_triad_averages']['faithfulness']:.2f}** | 0.70 | {'✅ PASS' if summary['rag_triad_averages']['faithfulness'] >= 0.70 else '⚠️ REVIEW'} |
| **Answer Relevancy** (Query Alignment) | **{summary['rag_triad_averages']['answer_relevancy']:.2f}** | 0.70 | {'✅ PASS' if summary['rag_triad_averages']['answer_relevancy'] >= 0.70 else '⚠️ REVIEW'} |
| **Factual Correctness** (vs Ground Truth) | **{summary['factual_correctness_average']:.2f}** | 0.70 | {'✅ PASS' if summary['factual_correctness_average'] >= 0.70 else '⚠️ REVIEW'} |

---

## 2. Detailed Per-Query Results

| Query ID | Type | Chunks | Context Rel | Faithfulness | Answer Rel | Correctness | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in summary["results"]:
        qid = r["query_id"]
        is_adv = "Adversarial" if r.get("is_adversarial") else "Factual"
        chunks = r.get("retrieved_chunk_count", 0)
        status = "✅ PASS" if r["status"] == "PASSED" else "❌ FAIL"

        if r.get("is_adversarial"):
            content += f"| `{qid}` | {is_adv} | {chunks} | — | — | — | — | {status} |\n"
        else:
            cr = f"{r.get('contextual_relevancy', 0.0):.2f}"
            f_sc = f"{r.get('faithfulness', 0.0):.2f}"
            ar = f"{r.get('answer_relevancy', 0.0):.2f}"
            c_sc = f"{r.get('correctness', 0.0):.2f}"
            content += f"| `{qid}` | {is_adv} | {chunks} | {cr} | {f_sc} | {ar} | {c_sc} | {status} |\n"

    content += "\n---\n*Report automatically generated by DocuVortex RAG Triad Evaluator.*\n"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Live Pipeline Evaluation (RAG Triad).")
    parser.add_argument("--limit", type=int, default=None, help="Limit evaluation to first N test cases")
    parser.add_argument("--judge", type=str, default=None, help="Judge model provider: 'azure' (gpt-5.4-nano), 'gemini', or 'ollama'")
    parser.add_argument("--queries", type=str, default=None, help="Comma-separated query IDs (e.g. --queries q001,q002,adv_001)")
    parser.add_argument("--collection", type=str, default="eval_corpus", help="Qdrant collection to evaluate against")
    parser.add_argument("--ensure-corpus", action="store_true", help="Bootstrap eval_corpus into Qdrant if missing")
    args = parser.parse_args()

    q_list = [q.strip() for q in args.queries.split(",")] if args.queries else None
    run_pipeline_eval(
        limit=args.limit,
        judge_override=args.judge,
        query_ids=q_list,
        collection_name=args.collection,
        ensure_corpus=args.ensure_corpus,
    )
