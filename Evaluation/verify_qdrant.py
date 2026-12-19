"""
Evaluation/verify_qdrant.py
---------------------------
Checks the status of collections and vector counts in Cloud Qdrant.
Usage:
    python Evaluation/verify_qdrant.py
    python Evaluation/verify_qdrant.py --collection eval_machine_learning
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from qdrant_client import QdrantClient

def check_qdrant(collection_name: str | None = None):
    url = os.environ.get("QDRANT_URL")
    api_key = os.environ.get("QDRANT_API_KEY")

    if not url:
        print("❌ Error: QDRANT_URL is not set in environment or .env file.")
        return

    print("=" * 60)
    print("🔍 Cloud Qdrant Inspection")
    print(f"🌐 Endpoint: {url}")
    print("=" * 60)

    try:
        client = QdrantClient(url=url, api_key=api_key, timeout=20)
        collections_resp = client.get_collections()
        collections = collections_resp.collections
        print(f"\n📂 Total Collections Found: {len(collections)}")

        if not collections:
            print("  (No collections exist currently on this cluster.)")
            return

        for c in collections:
            c_name = c.name
            try:
                info = client.get_collection(collection_name=c_name)
                vectors_count = info.vectors_count or info.points_count or 0
                params = info.config.params.vectors
                dim = getattr(params, "size", None)
                if dim is None and isinstance(params, dict):
                    dim = params.get("size")
                distance = getattr(params, "distance", None)
                if distance is None and isinstance(params, dict):
                    distance = params.get("distance")

                star = "⭐ " if (collection_name and c_name == collection_name) else "  • "
                print(f"{star}Collection: {c_name:<28} | Points/Vectors: {vectors_count:<6} | Dim: {dim} | Distance: {distance}")
            except Exception as e:
                print(f"  • Collection: {c_name} (Error reading details: {e})")

        if collection_name:
            print(f"\nTarget Collection '{collection_name}':")
            target_exists = any(c.name == collection_name for c in collections)
            if target_exists:
                info = client.get_collection(collection_name=collection_name)
                count = info.points_count or info.vectors_count or 0
                print(f"  ✅ Exists! Stored Points/Vectors: {count}")
                if count > 0:
                    print("  ✅ Ingestion is confirmed complete and populated.")
                else:
                    print("  ⚠️ Collection exists but is empty (0 points).")
            else:
                print(f"  ❌ Does not exist yet.")

        print("\n" + "=" * 60)

    except Exception as e:
        print(f"❌ Failed to connect to Qdrant: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify Cloud Qdrant collections and counts.")
    parser.add_argument("--collection", "-c", type=str, default="eval_machine_learning", help="Target collection to check.")
    args = parser.parse_args()
    check_qdrant(collection_name=args.collection)
