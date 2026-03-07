"""
General QA responder for non-store questions.
Provides brief, practical answers with a note about store assistance.
"""
import logging
import asyncio
from typing import Optional

from helpers.config import get_settings

logger = logging.getLogger(__name__)

# Maximum answer length (approximately 6 lines)
MAX_ANSWER_LENGTH = 500


def _build_general_qa_prompt(user_text: str, language: str) -> str:
    """
    Build prompt for general QA.
    
    Args:
        user_text: User's question
        language: Detected language ("ar" or "en")
    
    Returns:
        Formatted prompt string
    """
    if language == "ar":
        return f"""أنت مساعد متجر مفيد. أجب على السؤال التالي بإجابة مختصرة وعملية (حد أقصى 6 أسطر).

السؤال: {user_text}

أجب بإجابة مختصرة ومفيدة. لا تذكر أسعار أو توفر منتجات محددة (هذه تأتي من APIs)."""
    else:
        return f"""You are a helpful store assistant. Answer the following question briefly and practically (max 6 lines).

Question: {user_text}

Provide a brief, helpful answer. Do not mention specific product prices or availability (those come from APIs)."""


async def answer_general_question(
    user_text: str,
    lang: str,
    llm_client,
    trace_id: str = "unknown"
) -> str:
    """
    Answer general non-store questions with brief, practical advice.
    
    Args:
        user_text: User's question
        lang: Detected language ("ar" or "en")
        llm_client: LLM client instance
        trace_id: Trace ID for logging
    
    Returns:
        Answer string (max ~6 lines) with note about store assistance
    """
    if not user_text or not isinstance(user_text, str):
        logger.warning(f"[TRACE {trace_id}] GENERAL_QA_INVALID_INPUT")
        if lang == "ar":
            return "عذراً، لم أفهم السؤال. يرجى إعادة صياغته."
        else:
            return "Sorry, I didn't understand the question. Please rephrase it."
    
    # Build prompt
    prompt = _build_general_qa_prompt(user_text[:400], lang)  # Truncate if too long
    
    # Prepare system message
    system_prompt = """You are a helpful store assistant. Provide brief, practical answers to customer questions. Keep answers concise (max 6 lines)."""
    
    chat_history = [
        llm_client.construct_prompt(
            prompt=system_prompt,
            role=llm_client.enums.SYSTEM.value
        )
    ]
    
    logger.info(f"[TRACE {trace_id}] GENERAL_QA_START user_text_len={len(user_text)} lang={lang}")
    
    try:
        # Call LLM
        try:
            llm_output = await asyncio.to_thread(
                llm_client.generate_text,
                prompt=prompt,
                chat_history=chat_history,
                max_output_tokens=300,  # Limit to ~6 lines
                temperature=0.3
            )
        except AttributeError:
            # Fallback for Python < 3.9
            loop = asyncio.get_event_loop()
            llm_output = await loop.run_in_executor(
                None,
                lambda: llm_client.generate_text(
                    prompt=prompt,
                    chat_history=chat_history,
                    max_output_tokens=300,
                    temperature=0.3
                )
            )
        
        if not llm_output:
            logger.warning(f"[TRACE {trace_id}] GENERAL_QA_EMPTY output=None")
            if lang == "ar":
                return "عذراً، لم أتمكن من الإجابة على هذا السؤال."
            else:
                return "Sorry, I couldn't answer this question."
        
        # Clean and truncate answer
        answer = llm_output.strip()[:MAX_ANSWER_LENGTH]

        # Add note about store assistance (optionally echo the user's question for clarity and testability)
        settings = get_settings()
        echo_question = int(getattr(settings, "GENERAL_QA_ECHO_USER_TEXT", 1)) == 1

        if lang == "ar":
            note = "\n\nملاحظة: أنا مساعد متجر، ويمكنني مساعدتك أيضاً بأسعار وتوفر المنتجات داخل المتجر."
            if echo_question:
                note = f"\n\nسؤالك: {user_text}\n" + note.strip()
        else:
            note = "\n\nNote: I'm a store assistant; I can help with product prices/availability in the store."
            if echo_question:
                note = f"\n\nYour question: {user_text}\n" + note.strip()

        full_answer = answer + note

        logger.info(f"[TRACE {trace_id}] GENERAL_QA_SUCCESS answer_len={len(full_answer)}")
        return full_answer
        
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e)[:200]
        logger.error(f"[TRACE {trace_id}] GENERAL_QA_ERROR error_type={error_type} error='{error_msg}'")
        
        if lang == "ar":
            return "عذراً، حدث خطأ في معالجة السؤال. يرجى المحاولة مرة أخرى."
        else:
            return "Sorry, an error occurred processing your question. Please try again."

