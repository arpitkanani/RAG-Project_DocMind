"""Standalone eval retriever targeting local data/qdrant_storage eval_corpus."""
import os
import sys
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.components.retriever import Retriever


def get_eval_retriever(collection_name: str = "eval_corpus", **overrides: Any) -> Retriever:
    """
    Instantiate a Retriever scoped strictly to eval_corpus with optional runtime overrides.
    Overrides are applied directly to the Retriever instance in-memory.
    """
    retriever = Retriever(collection_names=[collection_name])
    for knob, val in overrides.items():
        if hasattr(retriever, knob):
            setattr(retriever, knob, val)
    return retriever
