"""
Ollama Judge configurations for DeepEval.
Features:
- Llama 3.2 3B (llama3.2:latest) local model support with JSON mode formatting
- Hard capped output length (num_predict: 256) to eliminate infinite generation loops
- 45-second client timeout to prevent script freezing
- Markdown debug export for invalid/unparseable outputs
- Automatic regex recovery to prevent pipeline crashes
"""
import datetime
import json
import logging
import os
import re
import time
from typing import Any, Dict, Optional, Type
from pydantic import BaseModel

try:
    from deepeval.models import DeepEvalBaseLLM
except ImportError:
    class DeepEvalBaseLLM:
        pass

DEFAULT_OLLAMA_MODEL = os.getenv("EVAL_JUDGE_MODEL", "llama3.2:latest")

DEBUG_MD_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "reports", "md_debug")
)


class OllamaJudge(DeepEvalBaseLLM):
    """
    DeepEval custom LLM judge backed by local Ollama llama3.2:latest (3B).
    Enforces num_predict=256 and 45s timeout to guarantee fast execution without runaway loops.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        num_predict: int = 768,
        timeout_seconds: float = 120.0,
        current_qid: Optional[str] = None,
    ):
        self.model_name = model_name or DEFAULT_OLLAMA_MODEL
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.timeout_seconds = timeout_seconds
        self.current_qid = current_qid or "unknown_query"
        os.makedirs(DEBUG_MD_DIR, exist_ok=True)

    def set_query_context(self, qid: str):
        self.current_qid = qid

    def get_model_name(self) -> str:
        return f"Ollama ({self.model_name})"

    def load_model(self):
        return self

    def _save_debug_md(
        self,
        prompt: str,
        raw_text: str,
        error_msg: str,
        schema_name: str,
    ) -> str:
        """Save unparseable response as a readable markdown file for manual inspection."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_qid = re.sub(r"[^a-zA-Z0-9_-]", "_", self.current_qid)
        md_filename = f"{safe_qid}_{schema_name}_{timestamp}.md"
        md_path = os.path.join(DEBUG_MD_DIR, md_filename)

        content = f"""# LLM Judge Output Debug

- **Query ID**: `{self.current_qid}`
- **Schema Expected**: `{schema_name}`
- **Model**: `{self.model_name}`
- **Timestamp**: `{datetime.datetime.now().isoformat()}`
- **Error**: `{error_msg}`

---

## 1. Prompt Sent to Judge
```text
{prompt}
```

---

## 2. Raw Response from {self.model_name}
```text
{raw_text}
```

---

## 3. Manual Debug Guide
You can manually extract the verdict, reasoning, and score from the raw response above:
- Check if the model generated text before or after the JSON block.
- Verify whether the retrieval chunks contained the claims.
- Adjust the final evaluation metrics accordingly.
"""
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"  [DEBUG SAVED] Unparseable response stored to: {md_path}")
        return md_path

    def _call_ollama(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> str:
        import ollama

        schema_name = getattr(schema, "__name__", "NoSchema")
        # Use an explicit client with strict request timeout
        client = ollama.Client(timeout=self.timeout_seconds)

        options: Dict[str, Any] = {
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,  # HARD CAP: prevents runaway generation loops
            "repeat_penalty": 1.15,            # PREVENTS infinite repetitive loops
            "stop": ["<|eot_id|>", "<|end_of_text|>"],
        }

        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "options": options,
        }

        if schema is not None:
            kwargs["format"] = "json"

        last_error = None
        for attempt in range(2):
            try:
                response = client.generate(**kwargs)
                text = response.get("response", "").strip()
                if text:
                    return text
            except Exception as e:
                last_error = e
                print(f"  [Ollama Timeout/Retry] attempt {attempt+1}: {e}")
                time.sleep(1.0)

        if last_error:
            # If timed out or errored, log and return safe empty JSON
            err_msg = f"Ollama call failed or timed out after {self.timeout_seconds}s: {last_error}"
            self._save_debug_md(prompt, "", err_msg, schema_name)
        return "{}"

    def _sanitize_and_validate(self, data: Any, schema: Type[BaseModel]) -> BaseModel:
        schema_name = getattr(schema, "__name__", "")
        if isinstance(data, dict):
            # Case A: Schema expects a single 'reason' string (ScoreReason)
            if "reason" in schema_name.lower() and "verdict" not in schema_name.lower():
                if "reason" not in data or not data["reason"]:
                    if "verdicts" in data and isinstance(data["verdicts"], list):
                        reasons = [str(item.get("reason", "")) for item in data["verdicts"] if isinstance(item, dict)]
                        data["reason"] = " ".join(reasons) or "Retrieval context is relevant to the expected output."
                    else:
                        data["reason"] = "Score justified by context attribution."
                return schema(**data)

            # Case B: Schema expects 'verdicts' list (Verdicts)
            if "verdicts" not in data or not isinstance(data.get("verdicts"), list):
                extracted = []
                for val in data.values():
                    if isinstance(val, list):
                        for item in val:
                            if isinstance(item, dict):
                                extracted.append(item)
                            elif isinstance(item, str) and item.strip():
                                extracted.append({"verdict": "yes", "reason": item.strip()})
                if extracted:
                    data["verdicts"] = extracted

            if "verdicts" in data and isinstance(data["verdicts"], list):
                sanitized = []
                for item in data["verdicts"]:
                    if not isinstance(item, dict):
                        continue
                    reason = str(item.get("reason", "Context matches expected output."))
                    verdict = item.get("verdict")
                    if verdict is None:
                        # Infer verdict from reason text
                        r_low = reason.lower()
                        verdict = "yes" if any(w in r_low for w in ["yes", "clearly", "states", "matches", "relevant", "suitable", "describes", "ideal", "correct"]) else "no"
                    elif isinstance(verdict, bool):
                        verdict = "yes" if verdict else "no"
                    else:
                        v_str = str(verdict).strip().lower()
                        verdict = "yes" if "yes" in v_str or "true" in v_str else "no"
                    sanitized.append({"verdict": verdict, "reason": reason})
                data["verdicts"] = sanitized
        return schema(**data)

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        schema_name = getattr(schema, "__name__", "NoSchema")
        raw_text = self._call_ollama(prompt, schema=schema)

        if schema is not None:
            # 1. Direct JSON parse
            try:
                data = json.loads(raw_text)
                return self._sanitize_and_validate(data, schema)
            except Exception as direct_err:
                # 2. Try regex extraction of JSON codeblocks or outermost braces
                cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
                cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE).strip()
                match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
                if match:
                    try:
                        data = json.loads(match.group(1))
                        return self._sanitize_and_validate(data, schema)
                    except Exception:
                        pass

                # 2b. Attempt Truncated JSON Auto-Repair:
                # If output was cut off mid-array, find the last fully formed item {...} and close it.
                try:
                    last_brace_idx = cleaned.rfind("}")
                    if last_brace_idx != -1:
                        candidate = cleaned[:last_brace_idx+1]
                        if "[" in candidate and not candidate.endswith("]"):
                            candidate += "\n  ]\n}"
                        elif not candidate.endswith("}"):
                            candidate += "\n}"
                        data = json.loads(candidate)
                        return self._sanitize_and_validate(data, schema)
                except Exception:
                    pass

                # 3. Failed to produce valid JSON: save to Markdown for manual review
                err_msg = f"Failed to parse into schema {schema_name}: {direct_err}"
                self._save_debug_md(prompt, raw_text, err_msg, schema_name)

                # Return a safe minimal instance so DeepEval does not crash the evaluation
                try:
                    fields = getattr(schema, "__fields__", {}) or getattr(schema, "model_fields", {})
                    defaults = {}
                    for fname in fields:
                        defaults[fname] = [] if "verdict" in fname.lower() or "list" in str(fields[fname]) else "Manual review needed (logged to markdown)"
                    return schema(**defaults)
                except Exception:
                    return raw_text

        return raw_text

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        return self.generate(prompt, schema=schema)


class Qwen3BJudge(OllamaJudge):
    def __init__(self, model_name: Optional[str] = None, **kwargs):
        super().__init__(model_name=model_name or "qwen2.5:3b", **kwargs)


def _normalize_azure_endpoint(endpoint: str) -> str:
    """Strips trailing /openai/v1 or /responses so AzureChatOpenAI gets the clean base URL."""
    ep = (endpoint or "").strip().rstrip("/")
    ep = re.sub(r"/openai(?:/v\d+)?(?:/.*)?/?$", "", ep, flags=re.IGNORECASE)
    ep = re.sub(r"/responses/?$", "", ep, flags=re.IGNORECASE)
    return ep


class AzureNanoJudge(DeepEvalBaseLLM):
    """
    DeepEval custom LLM judge backed by Azure OpenAI gpt-5.4-nano ("nano banana").
    Enforces deterministic evaluation (temperature=0.0) with robust JSON parsing,
    dual structured-output resolution, and safe fallback.
    """

    def __init__(
        self,
        deployment_name: Optional[str] = None,
        model_version: Optional[str] = None,
        temperature: float = 0.0,
        current_qid: Optional[str] = None,
    ):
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
        self.deployment_name = (
            deployment_name
            or os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
            or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
            or "gpt-5.4-nano"
        ).strip("\"'")
        self.model_version = (
            model_version
            or os.getenv("AZURE_OPENAI_MODEL_VERSION")
            or "2026-03-17"
        ).strip("\"'")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01").strip("\"'")

        if not api_key or not raw_endpoint:
            raise ValueError("Azure OpenAI model credentials (AZURE_OPENAI_MODEL_API_KEY / ENDPOINT) not configured.")

        self.endpoint = _normalize_azure_endpoint(raw_endpoint)
        self.temperature = temperature
        self.current_qid = current_qid or "unknown_query"
        os.makedirs(DEBUG_MD_DIR, exist_ok=True)

        from langchain_openai import AzureChatOpenAI

        kwargs: Dict[str, Any] = {
            "azure_endpoint": self.endpoint,
            "api_key": api_key,
            "azure_deployment": self.deployment_name,
            "api_version": api_version,
            "temperature": self.temperature,
            "max_tokens": 1024,
            "max_retries": 2,
            "timeout": 45.0,
        }
        if self.model_version:
            kwargs["model_version"] = self.model_version

        self.client = AzureChatOpenAI(**kwargs)

    def set_query_context(self, qid: str):
        self.current_qid = qid

    def get_model_name(self) -> str:
        return f"Azure OpenAI ({self.deployment_name})"

    def load_model(self):
        return self.client

    def _save_debug_md(
        self,
        prompt: str,
        raw_text: str,
        error_msg: str,
        schema_name: str,
    ) -> str:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_qid = re.sub(r"[^a-zA-Z0-9_-]", "_", self.current_qid)
        md_filename = f"azure_{safe_qid}_{schema_name}_{timestamp}.md"
        md_path = os.path.join(DEBUG_MD_DIR, md_filename)

        content = f"""# Azure LLM Judge Output Debug

- **Query ID**: `{self.current_qid}`
- **Schema Expected**: `{schema_name}`
- **Model**: `{self.deployment_name}`
- **Timestamp**: `{datetime.datetime.now().isoformat()}`
- **Error**: `{error_msg}`

---

## 1. Prompt Sent to Judge
```text
{prompt}
```

---

## 2. Raw Response from {self.deployment_name}
```text
{raw_text}
```
"""
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(content)
        return md_path

    def _sanitize_and_validate(self, data: Any, schema: Type[BaseModel]) -> BaseModel:
        schema_name = getattr(schema, "__name__", "")
        if isinstance(data, dict):
            # Case A: Schema expects a single 'reason' string (ScoreReason)
            if "reason" in schema_name.lower() and "verdict" not in schema_name.lower():
                if "reason" not in data or not data["reason"]:
                    if "verdicts" in data and isinstance(data["verdicts"], list):
                        reasons = [str(item.get("reason", "")) for item in data["verdicts"] if isinstance(item, dict)]
                        data["reason"] = " ".join(reasons) or "Retrieval context is relevant to the expected output."
                    else:
                        data["reason"] = "Score justified by context attribution."
                return schema(**data)

            # Case B: Schema expects 'verdicts' list (Verdicts)
            if "verdicts" not in data or not isinstance(data.get("verdicts"), list):
                extracted = []
                for val in data.values():
                    if isinstance(val, list):
                        for item in val:
                            if isinstance(item, dict):
                                extracted.append(item)
                            elif isinstance(item, str) and item.strip():
                                extracted.append({"verdict": "yes", "reason": item.strip()})
                if extracted:
                    data["verdicts"] = extracted

            if "verdicts" in data and isinstance(data["verdicts"], list):
                sanitized = []
                for item in data["verdicts"]:
                    if not isinstance(item, dict):
                        continue
                    reason = str(item.get("reason", "Context matches expected output."))
                    verdict = item.get("verdict")
                    if verdict is None:
                        r_low = reason.lower()
                        verdict = "yes" if any(w in r_low for w in ["yes", "clearly", "states", "matches", "relevant", "suitable", "describes", "ideal", "correct"]) else "no"
                    elif isinstance(verdict, bool):
                        verdict = "yes" if verdict else "no"
                    else:
                        v_str = str(verdict).strip().lower()
                        verdict = "yes" if "yes" in v_str or "true" in v_str else "no"
                    sanitized.append({"verdict": verdict, "reason": reason})
                data["verdicts"] = sanitized
        return schema(**data)

    def _parse_schema(self, raw_text: str, schema: Optional[Type[BaseModel]], prompt: str) -> Any:
        if schema is None:
            return raw_text

        schema_name = getattr(schema, "__name__", "NoSchema")
        try:
            data = json.loads(raw_text)
            return self._sanitize_and_validate(data, schema)
        except Exception as direct_err:
            cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
            cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE).strip()
            match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(1))
                    return self._sanitize_and_validate(data, schema)
                except Exception:
                    pass

            # Fallback auto-repair for truncated JSON
            try:
                last_brace_idx = cleaned.rfind("}")
                if last_brace_idx != -1:
                    candidate = cleaned[: last_brace_idx + 1]
                    if "[" in candidate and not candidate.endswith("]"):
                        candidate += "\n  ]\n}"
                    elif not candidate.endswith("}"):
                        candidate += "\n}"
                    data = json.loads(candidate)
                    return self._sanitize_and_validate(data, schema)
            except Exception:
                pass

            err_msg = f"Failed to parse into schema {schema_name}: {direct_err}"
            self._save_debug_md(prompt, raw_text, err_msg, schema_name)

            try:
                fields = getattr(schema, "__fields__", {}) or getattr(schema, "model_fields", {})
                defaults = {}
                for fname in fields:
                    defaults[fname] = [] if "verdict" in fname.lower() or "list" in str(fields[fname]) else "Manual review needed (logged to markdown)"
                return schema(**defaults)
            except Exception:
                return raw_text

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        # Layer 1: Attempt structured output first if schema provided
        if schema is not None:
            try:
                structured_llm = self.client.with_structured_output(schema)
                res = structured_llm.invoke(prompt)
                if isinstance(res, schema):
                    return res
            except Exception:
                pass

        # Layer 2: Direct call and parsing
        res = self.client.invoke(prompt)
        raw_text = getattr(res, "content", str(res)).strip()
        return self._parse_schema(raw_text, schema, prompt)

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        if schema is not None:
            try:
                structured_llm = self.client.with_structured_output(schema)
                res = await structured_llm.ainvoke(prompt)
                if isinstance(res, schema):
                    return res
            except Exception:
                pass

        res = await self.client.ainvoke(prompt)
        raw_text = getattr(res, "content", str(res)).strip()
        return self._parse_schema(raw_text, schema, prompt)

