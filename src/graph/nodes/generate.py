import sys
from typing import Any, Dict

from langchain_core.output_parsers import StrOutputParser #type: ignore
from langchain_core.runnables import RunnableConfig

from src.chains.qa_chain import (
    FALLBACK_ANSWER,
    QA_PROMPT,
    _build_llm,
    build_citations,
    build_source_only_citations,
    format_docs,
    prepare_clean_chat_history,
    sanitize_answer,
)
from src.components.memory_manager import MemoryManager
from src.exception import CustomException
from src.graph.state import RAGState
from src.logger import logging
from src.utils.rate_limiter import (
    LLMRateLimitError,
    is_rate_limit_error,
    llm_rate_limiter,
    raise_as_rate_limit_error,
)


def fallback_node(state: RAGState) -> Dict[str, Any]:
    return {
        "raw_answer": FALLBACK_ANSWER,
        "final_answer": FALLBACK_ANSWER,
        "citations": "",
    }


async def generate_node(state: RAGState, config: RunnableConfig = None) -> Dict[str, Any]:
    """Generates the grounded answer from retrieved docs and chat history."""
    try:
        question = state["question"]
        chat_history = state.get("chat_history", [])
        docs = state.get("docs", [])

        # Format docs into the source block the prompt expects.
        # retrieve_qa_node and retrieve_summary_node have already merged
        # same-location chunks, so we just call format_docs here.
        sources = format_docs(docs)

        if not sources.strip() or sources == "No grounded source passages are available.":
            return {"raw_answer": FALLBACK_ANSWER}

        # Prevent chat history poisoning / refusal cascades / memory summary leaking / orphan question bleeding:
        # Strictly preserves balanced (Human, AI) turn pairs and drops fallback/refusal turns so no orphan questions linger.
        clean_chat_history = prepare_clean_chat_history(chat_history)

        llm = _build_llm()
        parser = StrOutputParser()
        chain = (QA_PROMPT | llm | parser).with_config(run_name="RAG_Generation_Chain")

        await llm_rate_limiter.aacquire()

        try:
            from src.utils.helpers import extract_text

            raw_answer = await chain.ainvoke(
                {
                    "sources": sources,
                    "question": question,
                    "chat_history": clean_chat_history,
                },
                config=config,
            )
            raw_answer = extract_text(raw_answer)
            logging.info("generate_node: raw_answer received (len=%d): %s", len(raw_answer), raw_answer[:200])
            if raw_answer and not any(raw_answer.rstrip().endswith(ch) for ch in (".", "!", "?", "```", "$", ")", "]", "*", '"')):
                logging.warning("generate_node: raw_answer appears to end without terminal punctuation (possible token truncation): %r", raw_answer[-60:])
        except Exception as e:
            raise_as_rate_limit_error(e)

        return {"raw_answer": raw_answer}
    except LLMRateLimitError:
        raise
    except Exception as e:
        if is_rate_limit_error(e):
            raise_as_rate_limit_error(e)
        raise CustomException(e, sys)


async def finalize_node(state: RAGState, config: RunnableConfig = None) -> Dict[str, Any]:
    """Sanitizes raw generation, builds citations, and asynchronously saves to PostgreSQL."""
    try:
        import json
        from src.utils.helpers import extract_text

        raw_answer = extract_text(state.get("raw_answer", ""))
        docs = state.get("docs", [])
        is_summary = state.get("is_summary", False)
        session_id = state.get("session_id", "default")
        user_id = state["user_id"]
        intent = state.get("intent", "")

        # Guard: Chitchat, conversational, clarification, and guardrail responses must NEVER be sanitized with document refusal rules
        if intent in ("chitchat", "conversational", "clarify", "guardrail"):
            final_answer = raw_answer or extract_text(state.get("generation", ""))
            if not final_answer:
                final_answer = "I'm here to help! Feel free to ask a question or upload a document."
            citations = ""
            db_save_text = final_answer
            if intent == "clarify":
                try:
                    c_data = json.loads(final_answer)
                    if isinstance(c_data, dict) and c_data.get("type") == "clarification":
                        opts = "\n- ".join(c_data.get("options", []))
                        db_save_text = f"{c_data.get('message', 'Please clarify your question:')}\n- {opts}"
                except Exception:
                    pass
            memory = MemoryManager(session_id=session_id, user_id=user_id)
            await memory.asave_message("ai", db_save_text)
            logging.info("Non-retrieval answer (intent=%s) finalized for session %s", intent, session_id)
            return {
                "clean_answer": final_answer,
                "final_answer": final_answer,
                "citations": citations,
            }

        if raw_answer == FALLBACK_ANSWER or not raw_answer:
            clean_answer = FALLBACK_ANSWER
            final_answer = FALLBACK_ANSWER
            citations = ""
        else:
            clean_answer = sanitize_answer(raw_answer)
            citations = ""

            if clean_answer == FALLBACK_ANSWER or FALLBACK_ANSWER in clean_answer:
                citations = ""
            elif is_summary:
                citations = build_source_only_citations(docs)
            else:
                citations = build_citations(docs, clean_answer)

            if clean_answer != FALLBACK_ANSWER and citations:
                final_answer = f"{clean_answer}\n\n{citations}"
            else:
                final_answer = clean_answer

        memory = MemoryManager(session_id=session_id, user_id=user_id)
        await memory.asave_message("ai", final_answer)

        logging.info("Answer finalized and persisted for session %s", session_id)
        return {
            "clean_answer": clean_answer,
            "final_answer": final_answer,
            "citations": citations,
        }
    except Exception as e:
        raise CustomException(e, sys)
