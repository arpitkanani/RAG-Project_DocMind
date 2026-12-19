from fastapi import APIRouter, Depends, HTTPException

from src.auth import get_current_user
from src.components.vector_store import VectorStore
from src.database.db import get_db_cursor
from src.logger import logging
from src.utils.helpers import build_error_response

router = APIRouter(tags=["Collections"])


@router.get("/collections")
async def list_collections(user_id: str = Depends(get_current_user)):
    """List only collections verified to belong to the authenticated user's sessions or bots."""
    try:
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT a.collection AS collection_name 
                FROM attachments a
                JOIN sessions s ON a.session_id = s.session_id
                WHERE s.user_id = %s
                UNION
                SELECT ('biz_' || b.bot_id) AS collection_name
                FROM deployed_bots b
                WHERE b.admin_id = %s;
                """,
                (user_id, user_id),
            )
            rows = cur.fetchall()
            user_collections = {r["collection_name"] for r in rows if r.get("collection_name")}

        all_collections = await VectorStore().alist_collections()
        # Return intersection of physically existing collections and user-owned collections
        filtered = [c for c in all_collections if c in user_collections]
        return {"collections": filtered}
    except Exception as exc:
        logging.exception("Failed to list collections")
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/collections/{collection_name}")
async def delete_collection(collection_name: str, user_id: str = Depends(get_current_user)):
    """Deletes a collection only after strictly verifying database ownership."""
    try:
        # Strictly verify ownership against PostgreSQL relational entities
        with get_db_cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT 1
                FROM attachments a
                JOIN sessions s ON a.session_id = s.session_id
                WHERE a.collection = %s AND s.user_id = %s
                UNION
                SELECT 1
                FROM deployed_bots b
                WHERE ('biz_' || b.bot_id) = %s AND b.admin_id = %s
                LIMIT 1;
                """,
                (collection_name, user_id, collection_name, user_id),
            )
            if not cur.fetchone():
                logging.warning("Unauthorized collection deletion attempt by user %s on %s", user_id, collection_name)
                raise HTTPException(status_code=403, detail="Forbidden: You do not own this collection.")

        logging.info("Authorized user %s deleting collection: %s", user_id, collection_name)
        deleted = await VectorStore(collection_name=collection_name).adelete_collection()
        if not deleted:
            return build_error_response(
                status_code=404,
                error_code="collection_not_found",
                message="Collection not found.",
                extra={"missing_collections": [collection_name]},
            )
        return {"success": True, "deleted_collection": collection_name}
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception("Failed to delete collection")
        raise HTTPException(status_code=500, detail=str(exc))
