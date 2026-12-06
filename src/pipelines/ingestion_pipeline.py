import sys
import yaml
import os
import re
from langsmith import traceable
from src.components.document_loader import DocumentLoader
from src.components.text_splitter import TextSplitter
from src.components.vector_store import VectorStore
from src.utils.file_helper import (
    validate_file,
    validate_file_size,
    delete_file_after_processing,
    save_uploaded_file,
)
from src.utils.youtube_helper import is_youtube_url,extract_video_id
from src.exception import CustomException
from src.logger import logging

with open("config/config.yaml") as f:
    config=yaml.safe_load(f)

class IngestionPipeline:
    """
    Connects all ingestion components into one clean pipeline.

    source (file path or YouTube URL)
        |
    DocumentLoader -> List[Document]
        |
    TextSplitter -> List[Document] (chunks)
        |
    VectorStore -> stored in ChromaDB

    """
    def __init__(self) :
        try:
            logging.info("Initializing Ingestion Pipeline components...")
            self.loader = DocumentLoader()
            self.splitter = TextSplitter()
            
            logging.info("Ingestion Pipeline ready.")

        except Exception as e:
            logging.error(f"Error initializing Ingestion Pipeline: {e}")
            raise CustomException(e, sys) # type: ignore
        
    @traceable(run_type="chain", name="ingestion_pipeline")
    def run(self, source:str,
            collection_name:str=None,
            clear_existing:bool = True,
            on_retry=None,
            progress_callback=None) -> dict:
        """
        Run full ingestion pipeline on any source.

        dict gives all this info cleanly
        FastAPI can return this as JSON response

        """
        try:
            logging.info(f"starting Ingestion :{source}")

            if collection_name is None:
                collection_name = self._get_collection_name(source)
            logging.info(f"Collection: {collection_name}")
            docs_iter = self.loader.load(source)
            logging.info("Started loading document stream")

            chunks_iter = self.splitter.lazy_split(docs_iter)
            logging.info("Started chunking stream")

            captured_chunks = []
            def _capturing_chunks(stream):
                for chunk in stream:
                    if len(captured_chunks) < 400:
                        captured_chunks.append({
                            "content": chunk.page_content,
                            "metadata": chunk.metadata or {},
                        })
                    yield chunk

            vs = VectorStore(collection_name=collection_name)

            if clear_existing:
                vs.delete_collection()
                logging.info("Existing collection cleared")

            chunks_count = [0]
            def wrapped_progress(count: int):
                chunks_count[0] = count
                if progress_callback:
                    progress_callback(count)

            try:
                vs.add_documents(_capturing_chunks(chunks_iter), on_retry=on_retry, progress_callback=wrapped_progress)
            except Exception:
                # Ingestion failed partway through -- don't leave a partially
                # populated, orphaned collection behind. Best-effort cleanup;
                # if this also fails, the original error is still what
                # surfaces to the user (that's the one that matters).
                try:
                    vs.delete_collection()
                    logging.warning(
                        "Cleaned up partial collection after failed ingestion: %s",
                        collection_name,
                    )
                except Exception:
                    logging.warning(
                        "Could not clean up partial collection: %s", collection_name
                    )
                raise

            if chunks_count[0] == 0:
                logging.warning("Ingestion finished with 0 chunks for %s", source)
                return {
                    "success": False,
                    "error": "No readable text could be extracted from this document. If this is a scanned PDF or contains only images, text extraction requires an OCR-readable PDF.",
                    "source": source,
                    "collection_name": collection_name,
                    "chunks_stored": 0,
                    "is_youtube": is_youtube_url(source),
                }

            result = {
                "success":         True,
                "source":          source,
                "collection_name": collection_name,
                "documents_loaded": 1, # Streamed
                "chunks_stored":   chunks_count[0],
                "chunks_data":     captured_chunks,
                "is_youtube":      is_youtube_url(source)
            }

            logging.info(
                f"Ingestion complete | "
                f"chunks: {chunks_count[0]} | "
                f"collection: {collection_name}"
            )
            return result

        except Exception as e:
            raise CustomException(e, sys) # type: ignore
        
    @traceable(run_type="chain", name="ingestion_pipeline")
    def run_from_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        collection_name: str | None = None,
        on_retry=None,
        progress_callback=None,
    ) -> dict:
        
        """
        Run ingestion from raw file bytes.
        """
        file_path = None
        try:
            logging.info(f"Ingesting from bytes: {filename}")

            # validate file before saving
            if not validate_file(filename):
                return {
                    "success": False,
                    "error":   f"File type not allowed: {filename}"
                }

            if not validate_file_size(file_bytes, filename):
                return {
                    "success": False,
                    "error":   f"File too large. Max {config['upload']['max_file_size_mb']}MB"
                }
            
            file_path = save_uploaded_file(file_bytes, filename)
            logging.info(f"File saved: {file_path}")

            # run normal pipeline on saved file
            result = self.run(file_path, collection_name=collection_name, on_retry=on_retry, progress_callback=progress_callback)
            return result

        except Exception as e:
            raise CustomException(e, sys)#type:ignore
        finally:
            if file_path and os.path.exists(file_path):
                delete_file_after_processing(file_path)
        
    
    def _get_collection_name(self, source:str) -> str:
        """Generate a collection name based on the source."""
        try:
            if is_youtube_url(source):
                # extract video ID for collection name
                
                video_id = extract_video_id(source)
                return f"youtube_{video_id}"
            filename = os.path.basename(source)
            name     = os.path.splitext(filename)[0]

            name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower())
            name = re.sub(r"_+", "_", name).strip("_") or "document"

            logging.info(f"Collection name: {name}")
            return name
        except Exception as e:
            raise CustomException(e, sys) # type: ignore