"""Golden dataset loader for evaluation runs."""
import json
import os
from typing import Any, Dict, List, Optional

GOLDEN_DATASET_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "golden_dataset.json")
)


def load_golden_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load the full 20-query golden dataset."""
    target_path = path or GOLDEN_DATASET_PATH
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"Golden dataset not found at: {target_path}")
    with open(target_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_golden_subset(query_ids: List[str], path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load a specific subset of golden queries by query_id."""
    all_queries = load_golden_dataset(path)
    id_set = set(query_ids)
    return [q for q in all_queries if q.get("query_id") in id_set]
