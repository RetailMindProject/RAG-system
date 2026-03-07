from .BaseController import BaseController
from models.db_schemes import Project, DataChunk
from stores.llm.LLMEnums import DocumentTypeEnum
from typing import List, Dict, Any, Optional
from fastapi import Request
import json
import logging
from nlp.intent_router import route_intent
from nlp.language_detector import detect_language
from nlp.pos_responses import (
    format_not_found_response,
    format_multiple_matches_response,
    format_single_match_response,
    get_confidence_note
)
import nlp.product_query_parser as product_query_parser
from nlp.product_query_parser import (
    PRICE_INQUIRY,
    AVAILABILITY_INQUIRY,
    PRODUCT_LOOKUP,
    UNKNOWN
)
from nlp.query_normalizer import propose_alternative_queries
from nlp.general_router import route_general_intent
from nlp.general_qa import answer_general_question
from nlp.pos_answer_rewriter import rewrite_pos_answer
from nlp.pos_response_rephraser import rephrase_pos_answer
from nlp.small_talk_detector import classify_general_qa, is_small_talk
from helpers.user_context_store import set_context, get_context
from integrations.pos_client import PosClient, PosApiError
from helpers.debug_http import safe_url, mask_api_key
from time import time

# Backwards-compatible re-export for tests/other callers that patch this symbol.
# Internal code should call via `product_query_parser.parse_user_message` so
# patching `nlp.product_query_parser.parse_user_message` works reliably.
parse_user_message = product_query_parser.parse_user_message

class NLPController(BaseController):

    def __init__(self, vectordb_client, generation_client, 
                 embedding_client, template_parser, pos_client=None):
        super().__init__()

        self.vectordb_client = vectordb_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser
        self.pos_client = pos_client
        self.logger = logging.getLogger(__name__)

    def create_collection_name(self, project_id: str):
        return f"collection_{project_id}".strip()
    
    def reset_vector_db_collection(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        return self.vectordb_client.delete_collection(collection_name=collection_name)
    
    def get_vector_db_collection_info(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        collection_info = self.vectordb_client.get_collection_info(collection_name=collection_name)

        return json.loads(
            json.dumps(collection_info, default=lambda x: x.__dict__)
        )
    
    def index_into_vector_db(self, project: Project, chunks: List[DataChunk],
                                   chunks_ids: List[int], 
                                   do_reset: bool = False):
        
        # step1: get collection name
        collection_name = self.create_collection_name(project_id=project.project_id)

        # step2: manage items
        texts = [ c.chunk_text for c in chunks ]
        metadata = [ c.chunk_metadata for c in  chunks]
        vectors = [
            self.embedding_client.embed_text(text=text, 
                                             document_type=DocumentTypeEnum.DOCUMENT.value)
            for text in texts
        ]

        # step3: create collection if not exists
        _ = self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=self.embedding_client.embedding_size,
            do_reset=do_reset,
        )

        # step4: insert into vector db
        _ = self.vectordb_client.insert_many(
            collection_name=collection_name,
            texts=texts,
            metadata=metadata,
            vectors=vectors,
            record_ids=chunks_ids,
        )

        return True

    def search_vector_db_collection(self, project: Project, text: str, limit: int = 10):

        try:
            # step1: get collection name
            collection_name = self.create_collection_name(project_id=project.project_id)
            self.logger.info(f"Searching collection: {collection_name}")

            # step2: get text embedding vector
            self.logger.info(f"Generating embedding for query: {text}")
            vector = self.embedding_client.embed_text(text=text, 
                                                     document_type=DocumentTypeEnum.QUERY.value)

            if not vector or len(vector) == 0:
                self.logger.error("Failed to generate embedding vector")
                return False

            self.logger.info(f"Generated embedding vector with {len(vector)} dimensions")

            # step3: do semantic search
            self.logger.info(f"Performing vector search with limit: {limit}")
            results = self.vectordb_client.search_by_vector(
                collection_name=collection_name,
                vector=vector,
                limit=limit
            )

            if not results:
                self.logger.warning("Vector search returned no results")
                return []

            self.logger.info(f"Vector search returned {len(results)} results")
            return results

        except Exception as exc:
            self.logger.exception(f"Error in search_vector_db_collection: {exc}")
            return []
    
    def answer_rag_question(self, project: Project, query: str, limit: int = 10):
        
        answer, full_prompt, chat_history = None, None, None

        try:
            # step1: retrieve related documents
            self.logger.info(f"Starting RAG process for project {project.project_id} with query: {query}")
            retrieved_documents = self.search_vector_db_collection(
                project=project,
                text=query,
                limit=limit,
            )

            no_docs = (not retrieved_documents or len(retrieved_documents) == 0)
            if no_docs:
                self.logger.warning(f"No documents retrieved for query: {query}. Falling back to general knowledge answer.")
            
            self.logger.info(f"Retrieved {len(retrieved_documents)} documents for query")
            
            # step2: Construct LLM prompt
            system_prompt = self.template_parser.get("rag", "system_prompt")
            if not system_prompt:
                self.logger.error("Failed to get system prompt from template parser")
                return answer, full_prompt, chat_history

            documents_prompts = "\n".join([
                self.template_parser.get("rag", "document_prompt", {
                        "doc_num": idx + 1,
                        "chunk_text": doc.text,
                })
                for idx, doc in enumerate(retrieved_documents or [])
            ])

            footer_prompt = self.template_parser.get("rag", "footer_prompt")
            if not footer_prompt:
                self.logger.error("Failed to get footer prompt from template parser")
                return answer, full_prompt, chat_history

            # step3: Construct Generation Client Prompts
            chat_history = [
                self.generation_client.construct_prompt(
                    prompt=system_prompt,
                    role=self.generation_client.enums.SYSTEM.value,
                )
            ]

            # Include the user's query explicitly to avoid the model thinking it's missing
            user_query_prompt = f"## User Question: {query}"
            if no_docs:
                # No documents: rely on model's general knowledge
                full_prompt = "\n\n".join([ user_query_prompt, footer_prompt ])
            else:
                full_prompt = "\n\n".join([ documents_prompts, user_query_prompt, footer_prompt])
            self.logger.info(f"Constructed full prompt with {len(full_prompt)} characters")

            # step4: Retrieve the Answer
            self.logger.info("Calling generation client to generate answer")
            answer = self.generation_client.generate_text(
                prompt=full_prompt,
                chat_history=chat_history
            )

            if not answer:
                self.logger.error("Generation client returned None answer")
                # Retry with minimal prompt leveraging general knowledge
                try:
                    minimal_history = [
                        self.generation_client.construct_prompt(
                            prompt=system_prompt,
                            role=self.generation_client.enums.SYSTEM.value,
                        )
                    ] if system_prompt else []
                    minimal_prompt = f"## User Question: {query}\n## Answer:"
                    self.logger.info("Retrying generation with minimal prompt (general knowledge)")
                    answer = self.generation_client.generate_text(
                        prompt=minimal_prompt,
                        chat_history=minimal_history
                    )
                except Exception:
                    pass

                # Fallback: try simple numeric aggregation if the user asked for averages over products
                try:
                    fallback = self._fallback_numeric_answer(query=query, retrieved_documents=retrieved_documents)
                    if fallback:
                        answer = fallback
                except Exception:
                    pass
            else:
                self.logger.info(f"Successfully generated answer with {len(answer)} characters")

        except Exception as exc:
            self.logger.exception(f"Error in answer_rag_question: {exc}")

        return answer, full_prompt, chat_history

    def _fallback_numeric_answer(self, query: str, retrieved_documents: list):
        """Try to compute a numeric answer (e.g., average default_price) from retrieved docs.
        This runs only when LLM generation fails.
        """
        import re
        q = (query or "").lower()
        wants_avg = any(k in q for k in ["average", "avg", "mean"]) or ("متوسط" in q)
        if not wants_avg:
            return None

        prices = []
        pattern = re.compile(r"default_price\s*:\s*([-+]?[0-9]*\.?[0-9]+)")
        for doc in retrieved_documents:
            text = getattr(doc, "text", "") or ""
            for m in pattern.finditer(text):
                try:
                    prices.append(float(m.group(1)))
                except Exception:
                    continue

        if not prices:
            return None

        avg_price = sum(prices) / len(prices)
        return f"Estimated average of products price based on retrieved data: {avg_price:.2f} (n={len(prices)})"
    
    def _get_trace_id(self, request: Optional[Request] = None) -> str:
        """Get trace ID from request state or return 'unknown'."""
        if request and hasattr(request.state, 'trace_id'):
            return request.state.trace_id
        return "unknown"
    
    async def answer_customer_question(
        self,
        request: Request,
        project_id: str,
        user_id: int,
        text: str,
        limit: int = 10
    ) -> Dict[str, Any]:
        """
        Main method for customer service assistant with user-scoped context.
        
        Args:
            request: FastAPI request object
            project_id: Project identifier
            user_id: User ID from JWT introspection
            text: User's query text
            limit: Maximum number of results
        
        Returns:
            Dict with answer, data_source, products, confidence_note
        """
        trace_id = self._get_trace_id(request)
        
        # Step 1: Detect language
        language = detect_language(text)
        self.logger.info(f"[TRACE {trace_id}] lang={language} input_len={len(text)} preview='{text[:60]}' user_id={user_id}")
        
        # Step 1.5: Check if user has context (for better follow-up detection)
        context = get_context(project_id, user_id)
        has_context = context is not None and context.get("last_route") in ["POS_LIVE", "RAG_DOCS", "LLM_GENERAL"]
        last_data_source = context.get("last_data_source") if context else None
        
        # Step 2: Route intent (POS_LIVE / RAG_DOCS / GENERAL_QA / FOLLOWUP)
        # Pass last_data_source for explicit POS_LIVE follow-up detection
        intent = route_general_intent(text, has_context=has_context, last_data_source=last_data_source)
        self.logger.info(f"[TRACE {trace_id}] route={intent} user_id={user_id} has_context={has_context}")
        
        # Step 3: Handle based on intent
        if intent == "POS_LIVE":
            result = await self._answer_pos_live(text, language, limit, request, project_id=project_id, user_id=user_id)
            # Save enhanced context with structured POS data
            products = result.get("products", [])[:5]
            
            # Build lightweight products array
            last_products = [{"id": p.get("id"), "name": p.get("name")} for p in products if p.get("id")]

            # Full products (required by persistent context schema)
            last_products_full = [
                {
                    "id": p.get("id"),
                    "name": p.get("name"),
                    "price": p.get("price"),
                    "available": p.get("available"),
                }
                for p in products
                if isinstance(p, dict) and p.get("id")
            ]
            
            # Determine selected product (single clear match)
            last_selected_product = None
            if len(products) == 1:
                product = products[0]
                last_selected_product = {"id": product.get("id"), "name": product.get("name")}
            
            ctx = {
                "last_route": "POS_LIVE",  # Keep for backward compatibility
                "last_data_source": "POS_LIVE",  # Explicit data source
                "last_intent": "POS_LIVE",
                "language": language,
                "last_pos_query": text,
                "last_user_query_text": text.strip(),  # Normalized query
                "last_pos_results": products,  # Full product objects
                "last_products": last_products,  # Legacy lightweight {id, name} array (used by follow-up/tests)
                "last_products_full": last_products_full,  # Full schema {id, name, price, available}
                "last_docs": [],
                "last_selected_product": last_selected_product,  # Single match if available
                "last_pos_intent": result.get("last_parsed_intent", PRODUCT_LOOKUP),
                "last_pos_product_ids": [p.get("id") for p in products if p.get("id")],
                "last_entities": []
            }
            set_context(project_id, user_id, ctx)
            return result
        
        elif intent == "RAG_DOCS":
            # Get project for RAG
            from models.ProjectModel import ProjectModel
            project_model = await ProjectModel.create_instance(db_client=request.app.db_client)
            project = await project_model.get_project_or_create_one(project_id=project_id)
            
            result = self._answer_rag_docs(project, text, limit, language, request)
            # Save enhanced context with question topic
            # Extract topic from question (simple keyword-based for now)
            topic_keywords = ["store", "location", "hours", "return", "policy", "delivery", 
                            "متجر", "موقع", "ساعات", "إرجاع", "سياسة", "توصيل"]
            topic = "general"
            for keyword in topic_keywords:
                if keyword.lower() in text.lower() or keyword in text:
                    topic = keyword
                    break
            
            ctx = {
                "last_route": "RAG_DOCS",  # Keep for backward compatibility
                "last_data_source": "RAG_DOCS",  # Explicit data source
                "last_intent": "RAG_DOCS",
                "language": language,
                "last_pos_query": text,  # Store original question for RAG follow-ups
                "last_user_query_text": text.strip(),
                "last_pos_results": [],
                "last_products": [],
                "last_products_full": [],
                "last_docs": [],
                "last_selected_product": None,
                "last_rag_topic": topic,
                "last_entities": []
            }
            set_context(project_id, user_id, ctx)
            return result
        
        elif intent == "GENERAL_QA":
            # Check if it's small talk (allowed) or out-of-scope (refuse)
            classification, is_allowed = classify_general_qa(text)
            
            if not is_allowed:
                # Out-of-scope: polite refusal
                self.logger.info(f"[TRACE {trace_id}] GENERAL_QA_REFUSED classification={classification} user_id={user_id}")
                if language == "ar":
                    answer = "عذراً، أنا مساعد متجر متخصص في مساعدتك بأسئلة المتجر. يمكنني مساعدتك بأسعار المنتجات، التوفر، موقع المتجر، ساعات العمل، سياسات الإرجاع، وغيرها من المعلومات المتعلقة بالمتجر."
                else:
                    answer = "Sorry, I'm a store assistant specialized in helping with store-related questions. I can help you with product prices, availability, store location, hours, return policies, and other store-related information."
                
                # Don't save context for refused questions
                return {
                    "answer": answer,
                    "data_source": "LLM_GENERAL",
                    "products": [],
                    "confidence_note": None
                }
            
            # Small talk or store-related: proceed with general QA
            answer = await answer_general_question(
                user_text=text,
                lang=language,
                llm_client=self.generation_client,
                trace_id=trace_id
            )
            # Save context
            ctx = {
                "last_route": "LLM_GENERAL",  # Keep for backward compatibility
                "last_data_source": "LLM_GENERAL",  # Explicit data source
                "last_intent": "LLM_GENERAL",
                "language": language,
                "last_pos_query": "",
                "last_user_query_text": text.strip(),
                "last_pos_results": [],
                "last_products": [],
                "last_products_full": [],
                "last_docs": [],
                "last_selected_product": None,
                "last_rag_topic": classification,  # Store classification for follow-ups
                "last_entities": []
            }
            set_context(project_id, user_id, ctx)
            return {
                "answer": answer,
                "data_source": "LLM_GENERAL",
                "products": [],
                "confidence_note": None
            }
        
        elif intent == "FOLLOWUP":
            return await self._handle_followup(
                request=request,
                project_id=project_id,
                user_id=user_id,
                text=text,
                language=language,
                limit=limit,
                trace_id=trace_id
            )
        
        else:
            # Fallback to GENERAL_QA - check if allowed
            classification, is_allowed = classify_general_qa(text)
            
            if not is_allowed:
                # Out-of-scope: polite refusal
                if language == "ar":
                    answer = "عذراً، أنا مساعد متجر متخصص في مساعدتك بأسئلة المتجر. يمكنني مساعدتك بأسعار المنتجات، التوفر، موقع المتجر، ساعات العمل، سياسات الإرجاع، وغيرها من المعلومات المتعلقة بالمتجر."
                else:
                    answer = "Sorry, I'm a store assistant specialized in helping with store-related questions. I can help you with product prices, availability, store location, hours, return policies, and other store-related information."
                
                return {
                    "answer": answer,
                    "data_source": "LLM_GENERAL",
                    "products": [],
                    "confidence_note": None
                }
            
            # Small talk: proceed
            answer = await answer_general_question(
                user_text=text,
                lang=language,
                llm_client=self.generation_client,
                trace_id=trace_id
            )
            return {
                "answer": answer,
                "data_source": "LLM_GENERAL",
                "products": [],
                "confidence_note": None
            }
    
    async def _handle_followup(
        self,
        request: Request,
        project_id: str,
        user_id: int,
        text: str,
        language: str,
        limit: int,
        trace_id: str
    ) -> Dict[str, Any]:
        """
        Handle follow-up questions using saved context.
        Supports follow-ups after POS_LIVE, RAG_DOCS, and GENERAL_QA.
        
        Args:
            request: FastAPI request
            project_id: Project identifier
            user_id: User ID
            text: Follow-up question
            language: Detected language
            limit: Maximum results
            trace_id: Trace ID
        
        Returns:
            Response dict
        """
        # Load context
        context = get_context(project_id, user_id)
        
        if not context:
            # No context available - ask for clarification
            self.logger.info(f"[TRACE {trace_id}] FOLLOWUP_NO_CONTEXT user_id={user_id}")
            if language == "ar":
                answer = "أي منتج تقصد؟ يرجى ذكر اسم المنتج أو السؤال عن منتج محدد."
            else:
                answer = "Which product do you mean? Please mention the product name or ask about a specific product."
            return {
                "answer": answer,
                "data_source": "LLM_GENERAL",
                "products": [],
                "confidence_note": "No previous context"
            }
        
        last_route = context.get("last_route", "")
        last_data_source = context.get("last_data_source", last_route)  # Use explicit data source
        last_pos_results = context.get("last_pos_results", [])
        last_products = context.get("last_products", [])  # Lightweight products array
        # New schema (optional): full product objects snapshot
        last_products_full = context.get("last_products_full", [])
        last_selected_product = context.get("last_selected_product")  # Single match if available
        last_pos_query = context.get("last_pos_query", "")
        last_pos_intent = context.get("last_pos_intent", PRODUCT_LOOKUP)
        last_pos_product_ids = context.get("last_pos_product_ids", [])
        last_rag_topic = context.get("last_rag_topic", "")
        
        self.logger.info(f"[TRACE {trace_id}] FOLLOWUP_CONTEXT_FOUND data_source={last_data_source} results_count={len(last_pos_results)} user_id={user_id}")
        
        # Handle POS_LIVE follow-ups - check explicit data source
        if last_data_source == "POS_LIVE" and (last_pos_results or last_products):
            # Parse follow-up to determine what user is asking
            text_lower = text.lower()
            text_original = text
            
            # Check for availability keywords (including attached pronouns)
            is_availability = any(kw in text_lower or kw in text_original for kw in [
                "متوفر", "متوفرة", "متوفرهم", "متوفرها", "متوفره",
                "available", "stock", "in stock", "out of stock"
            ])
            
            # Check for price keywords (including attached pronouns like "سعره", "سعرها")
            is_price = any(kw in text_lower or kw in text_original for kw in [
                "سعر", "ثمن", "سعره", "سعرها", "سعرهم", "ثمنه", "ثمنها", "ثمنهم",
                "price", "cost", "how much", "كم"
            ])
            
            # Also check for Arabic patterns with attached pronouns
            import re
            if not is_price:
                arabic_price_patterns = [
                    r'كم\s+(سعر|ثمن)[هه]',  # كم سعره/سعرها
                    r'(سعر|ثمن)[هه]',  # سعره/سعرها
                ]
                for pattern in arabic_price_patterns:
                    if re.search(pattern, text_original):
                        is_price = True
                        break
            
            # Determine follow-up intent
            followup_intent = PRODUCT_LOOKUP
            if is_price and not is_availability:
                followup_intent = PRICE_INQUIRY
            elif is_availability and not is_price:
                followup_intent = AVAILABILITY_INQUIRY
            elif is_price and is_availability:
                followup_intent = PRODUCT_LOOKUP  # Both
            
            # Use last_selected_product if available (single clear match)
            if last_selected_product and last_selected_product.get("id"):
                # Single product - fetch fresh details or use cached
                product_id = last_selected_product["id"]
                
                # Try to get product from cached results first
                product = None
                for p in last_pos_results:
                    if p.get("id") == product_id:
                        product = p
                        break
                
                # If not in cache, fetch from POS (shouldn't happen, but safe fallback)
                if not product and self.pos_client:
                    try:
                        product = await self.pos_client.get_product(product_id)
                        if product:
                            last_pos_results = [product]
                    except Exception as e:
                        self.logger.warning(f"[TRACE {trace_id}] FOLLOWUP_FETCH_PRODUCT_ERROR product_id={product_id} error={type(e).__name__}")
                        # Fall back to cached if available
                        if last_pos_results:
                            product = last_pos_results[0]
                
                if product:
                    # Rephrase answer using rephraser
                    answer = await rephrase_pos_answer(
                        user_text=text,
                        parsed_intent=followup_intent,
                        products=[product],
                        language=language,
                        total=1,
                        llm_client=self.generation_client,
                        trace_id=trace_id
                    )
                    
                    # Update context with new intent
                    ctx = {
                        "last_route": "POS_LIVE",
                        "last_data_source": "POS_LIVE",
                        "last_intent": "POS_LIVE",
                        "language": language,
                        "last_pos_query": last_pos_query,
                        "last_user_query_text": text.strip(),
                        "last_pos_results": [product],
                        "last_products": [{"id": product.get("id"), "name": product.get("name")}],
                        "last_products_full": [{
                            "id": product.get("id"),
                            "name": product.get("name"),
                            "price": product.get("price"),
                            "available": product.get("available"),
                        }],
                        "last_docs": [],
                        "last_selected_product": {"id": product.get("id"), "name": product.get("name")},
                        "last_pos_intent": followup_intent,
                        "last_pos_product_ids": [product.get("id")] if product.get("id") else [],
                        "last_entities": []
                    }
                    set_context(project_id, user_id, ctx)
                    
                    return {
                        "answer": answer,
                        "data_source": "POS_LIVE",
                        "products": [product],
                        "confidence_note": None
                    }
            
            # Multiple products - ask clarifying question
            if len(last_products) > 1:
                # Ask user to specify which product
                if language == "ar":
                    lines = ["وجدت عدة منتجات. أي منتج تقصد؟"]
                    for i, p in enumerate(last_products[:3], 1):  # Show top 3 for clarification
                        lines.append(f"{i}. {p.get('name', '')}")
                    answer = "\n".join(lines)
                else:
                    lines = ["I found multiple products. Which one do you mean?"]
                    for i, p in enumerate(last_products[:3], 1):
                        lines.append(f"{i}. {p.get('name', '')}")
                    answer = "\n".join(lines)
                
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": last_pos_results[:3] if last_pos_results else [],
                    "confidence_note": "Multiple products - need clarification"
                }
            
            # Fallback: use all products with rephrasing
            if last_pos_results:
                answer = await rephrase_pos_answer(
                    user_text=text,
                    parsed_intent=followup_intent,
                    products=last_pos_results[:5],
                    language=language,
                    total=len(last_pos_results),
                    llm_client=self.generation_client,
                    trace_id=trace_id
                )
                
                # Update context
                ctx = {
                    "last_route": "POS_LIVE",
                    "last_data_source": "POS_LIVE",
                    "last_intent": "POS_LIVE",
                    "language": language,
                    "last_pos_query": last_pos_query,
                    "last_user_query_text": text.strip(),
                    "last_pos_results": last_pos_results[:5],
                    "last_products": last_products[:5],
                    "last_products_full": last_products_full[:5] if isinstance(last_products_full, list) else [],
                    "last_docs": [],
                    "last_selected_product": last_selected_product,
                    "last_pos_intent": followup_intent,
                    "last_pos_product_ids": last_pos_product_ids,
                    "last_entities": []
                }
                set_context(project_id, user_id, ctx)
                
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": last_pos_results[:5],
                    "confidence_note": None
                }
        
        # Handle RAG_DOCS follow-ups
        elif last_route == "RAG_DOCS":
            # Re-query RAG with follow-up question, using last question as context.
            #
            # Avoid hitting the database here (tests provide a Mock db_client and patch `_answer_rag_docs`).
            # For RAG retrieval, we only need `project.project_id` to derive the collection name.
            project = Project(project_id=project_id)

            # Combine last question and follow-up for better context
            combined_query = f"{last_pos_query} {text}" if last_pos_query else text
            
            result = self._answer_rag_docs(project, combined_query, limit, language, request)
            
            # Update context
            ctx = {
                "last_route": "RAG_DOCS",
                "last_data_source": "RAG_DOCS",
                "last_intent": "RAG_DOCS",
                "language": language,
                "last_pos_query": combined_query,
                "last_pos_results": [],
                "last_products": [],
                "last_products_full": [],
                "last_docs": [],
                "last_rag_topic": last_rag_topic,
                "last_entities": []
            }
            set_context(project_id, user_id, ctx)
            
            return result
        
        # Handle GENERAL_QA follow-ups (small talk continuation)
        elif last_route == "LLM_GENERAL":
            # Continue general conversation
            answer = await answer_general_question(
                user_text=text,
                lang=language,
                llm_client=self.generation_client,
                trace_id=trace_id
            )
            
            # Update context
            ctx = {
                "last_route": "LLM_GENERAL",
                "last_data_source": "LLM_GENERAL",
                "last_intent": "LLM_GENERAL",
                "language": language,
                "last_pos_query": "",
                "last_pos_results": [],
                "last_products": [],
                "last_products_full": [],
                "last_docs": [],
                "last_rag_topic": last_rag_topic,
                "last_entities": []
            }
            set_context(project_id, user_id, ctx)
            
            return {
                "answer": answer,
                "data_source": "LLM_GENERAL",
                "products": [],
                "confidence_note": None
            }
        
        # No relevant context - ask for clarification
        if language == "ar":
            answer = "أي منتج تقصد؟ يرجى ذكر اسم المنتج أو السؤال عن منتج محدد."
        else:
            answer = "Which product do you mean? Please mention the product name or ask about a specific product."
        
        return {
            "answer": answer,
            "data_source": "LLM_GENERAL",
            "products": [],
            "confidence_note": "Need clarification"
        }
    
    async def answer_hybrid_question(self, project: Project, query: str, limit: int = 10, request: Optional[Request] = None) -> Dict[str, Any]:
        """
        Hybrid answer method that routes between POS live APIs and RAG documents (async).
        
        Returns:
            Dict with:
            - answer: str
            - data_source: "POS_LIVE" | "RAG_DOCS"
            - products: List[Dict] (for POS_LIVE)
            - confidence_note: Optional[str] (for POS_LIVE ambiguous cases)
            - full_prompt: Optional[str] (for RAG_DOCS)
            - chat_history: Optional[List] (for RAG_DOCS)
        """
        trace_id = self._get_trace_id(request)
        
        # Step 1: Detect language
        language = detect_language(query)
        self.logger.info(f"[TRACE {trace_id}] lang={language} input_len={len(query)} preview='{query[:60]}'")
        
        # Step 2: Route intent
        intent = route_intent(query)
        # Get routing reason (which keywords matched)
        route_reason = self._get_route_reason(query, intent)
        self.logger.info(f"[TRACE {trace_id}] route={intent} reason={route_reason}")
        
        if intent == "POS_LIVE":
            return await self._answer_pos_live(query, language, limit, request)
        else:
            return self._answer_rag_docs(project, query, limit, language, request)
    
    def _get_route_reason(self, query: str, intent: str) -> str:
        """Get human-readable reason for routing decision."""
        if intent == "RAG_DOCS":
            return "no_price_availability_keywords"
        
        query_lower = query.lower()
        reasons = []
        
        # Check price keywords
        price_keywords = ["price", "cost", "how much", "سعر", "كم", "بكم"]
        if any(kw in query_lower or kw in query for kw in price_keywords):
            reasons.append("price_keyword")
        
        # Check availability keywords
        avail_keywords = ["available", "stock", "have", "متوفر", "موجود", "عندكم"]
        if any(kw in query_lower or kw in query for kw in avail_keywords):
            reasons.append("availability_keyword")
        
        # Check product lookup patterns
        import re
        if re.search(r'\b\d{8,}\b', query):  # Barcode
            reasons.append("barcode_pattern")
        
        return "|".join(reasons) if reasons else "product_lookup_pattern"

    def _pos_clarification_message(self, language: str) -> str:
        """
        Legacy clarification phrasing used by existing tests/integrations.
        """
        if language == "ar":
            return "اكتب اسم المنتج أو العلامة التجارية أو الحجم لو سمحت."
        return "Please type the product name, brand, or size."
    
    async def _finalize_pos_response(
        self,
        user_text: str,
        intent: str,
        products: List[Dict[str, Any]],
        total: int,
        language: str,
        trace_id: str,
        base_answer: Optional[str] = None,
        confidence_note: Optional[str] = None
    ) -> str:
        """
        Centralized POS response finalization - ensures all POS_LIVE responses are polite and intent-matched.
        
        Args:
            user_text: Original user query
            intent: PRICE_INQUIRY | AVAILABILITY_INQUIRY | PRODUCT_LOOKUP | UNKNOWN
            products: List of product dicts (empty if not found)
            total: Total number of results
            language: "ar" or "en"
            trace_id: Trace ID for logging
            base_answer: Optional pre-formatted answer (will be rephrased if products exist)
            confidence_note: Optional confidence note
        
        Returns:
            Customer-friendly answer string
        """
        # If products exist, always use rephraser
        if products:
            return await rephrase_pos_answer(
                user_text=user_text,
                parsed_intent=intent,
                products=products,
                language=language,
                total=total,
                llm_client=self.generation_client,
                trace_id=trace_id
            )
        
        # No products: produce polite, intent-aware message
        if language == "ar":
            if intent == PRICE_INQUIRY:
                return "عذراً، لم أجد منتجاً مطابقاً للسعر المطلوب. يرجى المحاولة باسم المنتج أو العلامة التجارية أو الحجم."
            elif intent == AVAILABILITY_INQUIRY:
                return "عذراً، لم أجد منتجاً مطابقاً للتحقق من التوفر. يرجى المحاولة باسم المنتج أو العلامة التجارية أو الحجم."
            else:  # PRODUCT_LOOKUP or UNKNOWN
                return "عذراً، لم أجد منتجاً مطابقاً. يرجى المحاولة باسم المنتج أو العلامة التجارية أو الحجم."
        else:
            # English
            if intent == PRICE_INQUIRY:
                return "I couldn't find a matching product for the price inquiry. Please try with the product name, brand, or size."
            elif intent == AVAILABILITY_INQUIRY:
                return "I couldn't find a matching product to check availability. Please try with the product name, brand, or size."
            else:  # PRODUCT_LOOKUP or UNKNOWN
                return "I couldn't find a matching product. Please try with the product name, brand, or size."
    
    async def _answer_pos_live(self, user_text: str, language: str, limit: int = 10, request: Optional[Request] = None, project_id: Optional[str] = None, user_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Handle POS live query flow (async).
        Uses strict LLM parser with intent detection and anti-hallucination guardrails.
        
        Args:
            user_text: Original user message
            language: Detected language ("ar" or "en")
            limit: Maximum number of results
        
        Returns:
            Dict with answer, data_source="POS_LIVE", products, confidence_note
        """
        trace_id = self._get_trace_id(request)
        
        if not self.pos_client:
            self.logger.error("POS client not configured")
            answer = await self._finalize_pos_response(
                user_text=user_text,
                intent=UNKNOWN,
                products=[],
                total=0,
                language=language,
                trace_id=trace_id
            )
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": "POS client not configured",
                "last_parsed_intent": UNKNOWN
            }
        
        # Step 1: Parse user message with strict LLM parser
        parser_start = time()
        # Call via re-exported symbol for reliable test patching.
        parsed = await parse_user_message(
            user_text=user_text,
            lang=language,
            llm_client=self.generation_client,
            trace_id=trace_id
        )
        parser_latency_ms = (time() - parser_start) * 1000
        
        intent = parsed.get("intent", UNKNOWN)
        product_query = parsed.get("product_query", "")
        
        self.logger.info(f"[TRACE {trace_id}] PARSER_RESULT intent={intent} product_query='{product_query}' latency_ms={parser_latency_ms:.1f}")
        
        # PHASE 1 FIX: Detect referential product_query BEFORE calling POS search
        # If product_query is referential (pronouns, "سعره", "its price", etc.), redirect to follow-up handler
        import re
        is_referential = any(
            ref in product_query.lower() or ref in product_query
            for ref in ["it", "its", "they", "their", "this", "that", "هو", "هي", "هم", "هذا", "هذه", "هؤلاء"]
        ) or any(
            re.search(pattern, product_query)
            for pattern in [
                r'(سعر|ثمن)[هه]',  # سعره/سعرها
                r'متوفر[هه]',  # متوفره/متوفرها
                r'كم\s+(سعر|ثمن)[هه]',  # كم سعره/سعرها
            ]
        )
        
        if is_referential:
            self.logger.info(f"[TRACE {trace_id}] REFERENTIAL_QUERY_DETECTED product_query='{product_query}' - redirecting_to_followup")
            
            # If we have project_id and user_id, try to use follow-up handler
            if project_id and user_id:
                context = get_context(project_id, user_id)
                if context and context.get("last_data_source") == "POS_LIVE":
                    # Redirect to follow-up handler
                    self.logger.info(f"[TRACE {trace_id}] FOLLOWUP_REDIRECT_FROM_POS_LIVE user_id={user_id}")
                    return await self._handle_followup(
                        request=request,
                        project_id=project_id,
                        user_id=user_id,
                        text=user_text,  # Use original user_text, not product_query
                        language=language,
                        limit=limit,
                        trace_id=trace_id
                    )
            
            # No context or missing project_id/user_id: ask for clarification (polite, intent-aware)
            answer = await self._finalize_pos_response(
                user_text=user_text,
                intent=intent,
                products=[],
                total=0,
                language=language,
                trace_id=trace_id
            )
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": "Referential query - need product name",
                "last_parsed_intent": intent
            }
        
        # Step 2: Guardrails - if intent is POS-related but product_query is empty, return clarification
        pos_intents = {PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP}
        if intent in pos_intents and (not product_query or product_query.strip() == ""):
            self.logger.warning(f"[TRACE {trace_id}] BRANCH=clarification reason='intent_{intent}_but_empty_query'")
            answer = self._pos_clarification_message(language)
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": "Need product name",
                "last_parsed_intent": intent
            }
        
        # Step 3: If intent is UNKNOWN or product_query is empty, return clarification
        if intent == UNKNOWN or not product_query or product_query.strip() == "":
            self.logger.warning(f"[TRACE {trace_id}] BRANCH=clarification reason='intent_UNKNOWN_or_empty_query'")
            answer = self._pos_clarification_message(language)
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": "Need product name",
                "last_parsed_intent": intent
            }
        
        # Step 4: Search products using extracted query (NOT the full user sentence)
        try:
            # Validate product_query before calling POS
            if not product_query or not isinstance(product_query, str) or not product_query.strip():
                self.logger.error(f"Invalid product_query before POS call: type={type(product_query)}, value='{product_query}'")
                answer = await self._finalize_pos_response(
                    user_text=user_text,
                    intent=intent,
                    products=[],
                    total=0,
                    language=language,
                    trace_id=trace_id
                )
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": [],
                    "confidence_note": "Invalid product query",
                    "last_parsed_intent": intent
                }
            
            pos_start = time()
            self.logger.info(f"[TRACE {trace_id}] POS_SEARCH_START query='{product_query}' limit={limit}")
            if trace_id != "unknown":
                search_result = await self.pos_client.search_products(query=product_query, limit=limit, trace_id=trace_id)
            else:
                search_result = await self.pos_client.search_products(query=product_query, limit=limit)
            pos_latency_ms = (time() - pos_start) * 1000
            total = search_result.get("total", 0)
            items = search_result.get("items", [])
            
            self.logger.info(f"[TRACE {trace_id}] POS_SEARCH_SUCCESS total={total} items_returned={len(items)} latency_ms={pos_latency_ms:.1f} parser_latency_ms={parser_latency_ms:.1f}")
            
            if total == 0:
                # No products found - attempt query rescue with LLM normalizer
                # Only for POS-related intents (not general questions)
                pos_intents = {PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP}
                rescue_start_time = time()
                rescue_timeout = 2.5  # Total timeout budget for rescue (seconds)
                confidence_note_rescue = None  # Will be set if rescue succeeds
                
                if intent in pos_intents:
                    self.logger.info(f"[TRACE {trace_id}] QUERY_RESCUE_START intent={intent} original_query='{product_query}'")
                    
                    try:
                        # Propose alternative queries
                        normalizer_start = time()
                        alt_queries = await propose_alternative_queries(
                            user_text=user_text,
                            product_query=product_query,
                            lang=language,
                            llm_client=self.generation_client,
                            trace_id=trace_id
                        )
                        normalizer_latency_ms = (time() - normalizer_start) * 1000
                        
                        if alt_queries:
                            self.logger.info(f"[TRACE {trace_id}] QUERY_RESCUE_ALTERNATIVES proposed={alt_queries} count={len(alt_queries)} normalizer_latency_ms={normalizer_latency_ms:.1f}")
                            
                            # Try each alternative query (cap at 3 attempts)
                            rescue_success = False
                            successful_query = None
                            
                            for idx, alt_query in enumerate(alt_queries[:3], 1):  # Cap at 3
                                # Check timeout budget
                                elapsed = time() - rescue_start_time
                                if elapsed > rescue_timeout:
                                    self.logger.warning(f"[TRACE {trace_id}] QUERY_RESCUE_TIMEOUT elapsed={elapsed:.2f}s budget={rescue_timeout}s stopping")
                                    break
                                
                                self.logger.info(f"[TRACE {trace_id}] QUERY_RESCUE_ATTEMPT attempt={idx}/{len(alt_queries)} query='{alt_query}'")
                                
                                try:
                                    alt_pos_start = time()
                                    if trace_id != "unknown":
                                        alt_search_result = await self.pos_client.search_products(
                                            query=alt_query,
                                            limit=limit,
                                            trace_id=trace_id
                                        )
                                    else:
                                        alt_search_result = await self.pos_client.search_products(
                                            query=alt_query,
                                            limit=limit
                                        )
                                    alt_pos_latency_ms = (time() - alt_pos_start) * 1000
                                    
                                    alt_total = alt_search_result.get("total", 0)
                                    alt_items = alt_search_result.get("items", [])
                                    
                                    self.logger.info(f"[TRACE {trace_id}] QUERY_RESCUE_RESULT attempt={idx} query='{alt_query}' total={alt_total} latency_ms={alt_pos_latency_ms:.1f}")
                                    
                                    if alt_total > 0 and len(alt_items) > 0:
                                        # Success! Use this result
                                        rescue_success = True
                                        successful_query = alt_query
                                        search_result = alt_search_result
                                        total = alt_total
                                        items = alt_items
                                        pos_latency_ms = alt_pos_latency_ms
                                        
                                        self.logger.info(f"[TRACE {trace_id}] QUERY_RESCUE_SUCCESS query='{alt_query}' total={alt_total} attempt={idx}")
                                        break
                                        
                                except Exception as e:
                                    error_type = type(e).__name__
                                    self.logger.warning(f"[TRACE {trace_id}] QUERY_RESCUE_ERROR attempt={idx} query='{alt_query}' error_type={error_type} error='{str(e)[:100]}'")
                                    continue
                            
                            if rescue_success:
                                # Use the successful alternative result
                                # Set confidence note about corrected query (will be used in response assembly)
                                if language == "ar":
                                    confidence_note_rescue = f"تم استخدام استعلام محسّن: '{successful_query}'"
                                else:
                                    confidence_note_rescue = f"Used corrected query: '{successful_query}'"
                                
                                # We've updated total, items, and pos_latency_ms above
                                # Continue to response assembly below (will skip the not-found return)
                            else:
                                self.logger.info(f"[TRACE {trace_id}] QUERY_RESCUE_FAILED all_alternatives_returned_zero")
                                # Fall through to not-found response
                        else:
                            self.logger.info(f"[TRACE {trace_id}] QUERY_RESCUE_NO_ALTERNATIVES normalizer_returned_empty")
                            # Fall through to not-found response
                            
                    except Exception as e:
                        error_type = type(e).__name__
                        self.logger.error(f"[TRACE {trace_id}] QUERY_RESCUE_EXCEPTION error_type={error_type} error='{str(e)[:200]}'")
                        # Fall through to not-found response
                
                # If rescue succeeded, we have items and will continue to response assembly
                # Otherwise, return not-found
                if total == 0:
                    # No products found (rescue failed or not attempted)
                    self.logger.info(f"[TRACE {trace_id}] BRANCH=not_found reason='zero_products_after_rescue'")
                    answer = format_not_found_response(language, product_query)
                    return {
                        "answer": answer,
                        "data_source": "POS_LIVE",
                        "products": [],
                        "confidence_note": get_confidence_note(language, 0)
                    }
                # If we get here, rescue succeeded - continue to response assembly below
            
            # Response assembly (for both initial success and rescue success)
            # Use finalize_pos_response to ensure all responses are polite and intent-matched
            if total == 1 or len(items) == 1:
                # Single product match
                self.logger.info(f"[TRACE {trace_id}] BRANCH=single_match product_id={items[0].get('id', 'unknown')}")
                product = items[0]
                answer = await self._finalize_pos_response(
                    user_text=user_text,
                    intent=intent,
                    products=[product],
                    total=1,
                    language=language,
                    trace_id=trace_id
                )
                rescue_note = confidence_note_rescue if 'confidence_note_rescue' in locals() and confidence_note_rescue else None
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": [product],
                    "confidence_note": rescue_note,
                    "last_parsed_intent": intent  # Store for context
                }
            
            elif total > 1:
                # Multiple products - show top 5
                self.logger.info(f"[TRACE {trace_id}] BRANCH=multiple_matches total={total} showing_top=5")
                top_products = items[:5]
                answer = await self._finalize_pos_response(
                    user_text=user_text,
                    intent=intent,
                    products=top_products,
                    total=total,
                    language=language,
                    trace_id=trace_id
                )
                rescue_note = confidence_note_rescue if 'confidence_note_rescue' in locals() and confidence_note_rescue else None
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": top_products,
                    "confidence_note": rescue_note if rescue_note else get_confidence_note(language, total),
                    "last_parsed_intent": intent  # Store for context
                }
        
        except PosApiError as e:
            error_msg = str(e)
            self.logger.error(f"[TRACE {trace_id}] POS_FAIL error='{error_msg}'")
            
            # Use finalize_pos_response for polite error messages (intent-aware)
            # For API errors, we still want to be polite but may need more specific messaging
            answer = await self._finalize_pos_response(
                user_text=user_text,
                intent=intent,
                products=[],
                total=0,
                language=language,
                trace_id=trace_id
            )
            
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": f"POS API error: {error_msg}",
                "last_parsed_intent": intent
            }
        except Exception as e:
            self.logger.exception(f"[TRACE {trace_id}] POS_UNEXPECTED_ERROR error_type={type(e).__name__} error='{str(e)[:200]}'")
            answer = await self._finalize_pos_response(
                user_text=user_text,
                intent=intent,
                products=[],
                total=0,
                language=language,
                trace_id=trace_id
            )
            result = {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": f"Unexpected error: {str(e)}",
                "last_parsed_intent": intent
            }
            self.logger.info(f"[TRACE {trace_id}] RESP data_source=POS_LIVE products_count=0 has_confidence_note=true")
            return result
    
    def _clean_answer_from_sources(self, answer: str) -> str:
        """
        Remove any source references, document numbers, or technical details from answer.
        This ensures customer-facing answers are clean and professional.
        """
        if not answer:
            return answer
        
        import re
        
        # Remove patterns like "Document No: X", "Source: ...", "According to document X"
        # English patterns
        answer = re.sub(r'(?i)(document\s+no\.?\s*:?\s*\d+)', '', answer)
        answer = re.sub(r'(?i)(source\s*:?\s*[^\n]+)', '', answer)
        answer = re.sub(r'(?i)(according\s+to\s+document\s+\d+)', '', answer)
        answer = re.sub(r'(?i)(based\s+on\s+document\s+\d+)', '', answer)
        answer = re.sub(r'(?i)(from\s+document\s+\d+)', '', answer)
        answer = re.sub(r'(?i)(see\s+document\s+\d+)', '', answer)
        
        # Arabic patterns
        answer = re.sub(r'(المستند\s+رقم\s*:?\s*\d+)', '', answer)
        answer = re.sub(r'(المصدر\s*:?\s*[^\n]+)', '', answer)
        answer = re.sub(r'(حسب\s+المستند\s+\d+)', '', answer)
        answer = re.sub(r'(بناءً\s+على\s+المستند\s+\d+)', '', answer)
        answer = re.sub(r'(من\s+المستند\s+\d+)', '', answer)
        answer = re.sub(r'(راجع\s+المستند\s+\d+)', '', answer)
        
        # Remove citation patterns like [1], (Doc 1), etc.
        answer = re.sub(r'\[?\s*(?:doc|document|source)\s*\d+\s*\]?', '', answer, flags=re.IGNORECASE)
        answer = re.sub(r'\([^)]*(?:doc|document|source)\s*\d+[^)]*\)', '', answer, flags=re.IGNORECASE)
        
        # Clean up multiple spaces and newlines
        answer = re.sub(r'\s+', ' ', answer)
        answer = re.sub(r'\n\s*\n+', '\n\n', answer)
        
        return answer.strip()
    
    def _answer_rag_docs(self, project: Project, query: str, limit: int, language: str, request: Optional[Request] = None) -> Dict[str, Any]:
        """
        Handle RAG documents query flow (existing implementation).
        
        Returns:
            Dict with answer, data_source="RAG_DOCS", full_prompt, chat_history
        """
        answer, full_prompt, chat_history = self.answer_rag_question(
            project=project,
            query=query,
            limit=limit
        )
        
        # Clean answer from any source references before returning to customer
        cleaned_answer = self._clean_answer_from_sources(answer or "") if answer else ""
        
        return {
            "answer": cleaned_answer,
            "data_source": "RAG_DOCS",
            "products": [],
            "confidence_note": None,
            "full_prompt": full_prompt,
            "chat_history": chat_history
        }