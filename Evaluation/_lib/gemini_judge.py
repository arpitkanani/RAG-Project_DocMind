"""
Robust Google Gemini Judge for DeepEval.
Features:
- Multi-key rotation (reads active and commented-out keys from .env)
- Multi-model failover across Gemini 3.x models (auto-skips quota-exhausted models)
- Native Pydantic structured output with instant failover
- Rate-limit friendly pacing
"""
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Type
from pydantic import BaseModel

try:
    from deepeval.models import DeepEvalBaseLLM
except ImportError:
    class DeepEvalBaseLLM:
        pass

from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
]


def load_google_api_keys(env_path: Optional[str] = None) -> List[str]:
    """Extract all active and commented-out Google API keys from .env."""
    if env_path is None:
        env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

    keys: List[str] = []
    if not os.path.exists(env_path):
        env_key = os.getenv("GOOGLE_API_KEY")
        return [env_key] if env_key else []

    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Match GOOGLE_API_KEY=... or #GOOGLE_API_KEY=...
            match = re.match(r"^#?\s*GOOGLE_API_KEY\s*=\s*(.+)$", line)
            if match:
                raw_key = match.group(1).strip().strip("'\"")
                if raw_key and raw_key not in keys and not raw_key.startswith("your_"):
                    keys.append(raw_key)

    # Put active env key first
    active = os.getenv("GOOGLE_API_KEY")
    if active and active in keys:
        keys.remove(active)
        keys.insert(0, active)

    return keys


class GeminiJudge(DeepEvalBaseLLM):
    """DeepEval judge backed by Google Gemini with multi-key rotation and multi-model failover."""

    def __init__(
        self,
        models: Optional[List[str]] = None,
        keys: Optional[List[str]] = None,
        temperature: float = 0.0,
        request_delay: float = 1.0,
    ):
        self.models = models or list(DEFAULT_MODELS)
        self.keys = keys or load_google_api_keys()
        self.temperature = temperature
        self.request_delay = request_delay

        if not self.keys:
            raise ValueError("No Google API keys found in .env or environment!")

        self.current_model_idx = 0
        self.current_key_idx = 0
        self.exhausted_models: Set[str] = set()

    @property
    def current_model(self) -> str:
        # Pick the next non-exhausted model
        for offset in range(len(self.models)):
            idx = (self.current_model_idx + offset) % len(self.models)
            model = self.models[idx]
            if model not in self.exhausted_models:
                self.current_model_idx = idx
                return model
        # If all exhausted, reset and try anyway
        return self.models[self.current_model_idx % len(self.models)]

    @property
    def current_key(self) -> str:
        return self.keys[self.current_key_idx % len(self.keys)]

    def get_model_name(self) -> str:
        key_hint = f"...{self.current_key[-6:]}" if len(self.current_key) >= 6 else "key"
        return f"Gemini ({self.current_model} | {key_hint})"

    def load_model(self):
        return self

    def _rotate_key(self):
        old_idx = self.current_key_idx
        self.current_key_idx = (self.current_key_idx + 1) % len(self.keys)
        print(f"[Key Rotation] Switched from Key {old_idx + 1} to Key {self.current_key_idx + 1}")

    def _rotate_model(self):
        old_model = self.current_model
        self.current_model_idx = (self.current_model_idx + 1) % len(self.models)
        print(f"[Model Failover] Switched from '{old_model}' to '{self.current_model}'")

    def _extract_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("text") or item.get("content") or "")
            return " ".join(parts).strip()
        return str(content).strip() if content else ""

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        """Generate response with automatic key and model failover."""
        max_attempts = len(self.models) * len(self.keys) * 3
        last_exception = None

        for attempt in range(max_attempts):
            model_name = self.current_model
            api_key = self.current_key

            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=api_key,
                    temperature=self.temperature,
                    max_retries=1,
                )

                if schema is not None:
                    structured_llm = llm.with_structured_output(schema)
                    result = structured_llm.invoke(prompt)
                    if isinstance(result, schema):
                        time.sleep(self.request_delay)
                        return result
                    if isinstance(result, dict):
                        time.sleep(self.request_delay)
                        return schema(**result)

                # Plain invocation
                res = llm.invoke(prompt)
                raw_text = self._extract_text(res.content)

                if schema is not None:
                    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
                    cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE).strip()
                    try:
                        data = json.loads(cleaned)
                        time.sleep(self.request_delay)
                        return schema(**data)
                    except Exception:
                        pass

                time.sleep(self.request_delay)
                return raw_text

            except Exception as e:
                last_exception = e
                err_str = str(e).lower()

                # Check if daily quota is reached
                if "quota exceeded" in err_str or "exceeded your current quota" in err_str:
                    print(f"[Daily Quota Exhausted] Model '{model_name}' reached daily limit. Marking exhausted.")
                    self.exhausted_models.add(model_name)
                    self._rotate_model()
                    time.sleep(1.0)
                # Check for standard rate-limit (RPM or TPM burst)
                elif "429" in err_str or "resource_exhausted" in err_str:
                    print(f"[Rate Limit 429] Rotating key/model for '{model_name}'...")
                    if len(self.keys) > 1:
                        self._rotate_key()
                    else:
                        self._rotate_model()
                    time.sleep(2.0)
                # 503 Service Unavailable or 404 Not Found
                elif "503" in err_str or "unavailable" in err_str or "demand" in err_str or "404" in err_str:
                    print(f"[Model Unavailable 503/404] Switching from '{model_name}' to next model...")
                    self._rotate_model()
                    time.sleep(1.0)
                else:
                    # Unexpected error
                    print(f"[Error: {type(e).__name__}] {str(e)[:80]}. Retrying with next model...")
                    self._rotate_model()
                    time.sleep(1.5)

        if last_exception:
            raise last_exception
        return "{}"

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        return self.generate(prompt, schema=schema)
