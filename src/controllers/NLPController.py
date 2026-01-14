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
from nlp.product_query_parser import (
    parse_user_message,
    PRICE_INQUIRY,
    AVAILABILITY_INQUIRY,
    PRODUCT_LOOKUP,
    UNKNOWN
)
from nlp.query_normalizer import propose_alternative_queries
from nlp.general_router import route_general_intent
from nlp.general_qa import answer_general_question
from helpers.user_context_store import set_context, get_context
from integrations.pos_client import PosClient, PosApiError
from helpers.debug_http import safe_url, mask_api_key
from time import time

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
        
        # Step 2: Route intent (POS_LIVE / RAG_DOCS / GENERAL_QA / FOLLOWUP)
        intent = route_general_intent(text)
        self.logger.info(f"[TRACE {trace_id}] route={intent} user_id={user_id}")
        
        # Step 3: Handle based on intent
        if intent == "POS_LIVE":
            result = await self._answer_pos_live(text, language, limit, request)
            # Save context
            ctx = {
                "last_route": "POS_LIVE",
                "last_pos_query": text,
                "last_pos_results": result.get("products", [])[:5],  # Top 5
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
            # Save context
            ctx = {
                "last_route": "RAG_DOCS",
                "last_pos_query": "",
                "last_pos_results": [],
                "last_entities": []
            }
            set_context(project_id, user_id, ctx)
            return result
        
        elif intent == "GENERAL_QA":
            answer = await answer_general_question(
                user_text=text,
                lang=language,
                llm_client=self.generation_client,
                trace_id=trace_id
            )
            # Save context
            ctx = {
                "last_route": "LLM_GENERAL",
                "last_pos_query": "",
                "last_pos_results": [],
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
            # Fallback to GENERAL_QA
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
        last_pos_results = context.get("last_pos_results", [])
        last_pos_query = context.get("last_pos_query", "")
        
        self.logger.info(f"[TRACE {trace_id}] FOLLOWUP_CONTEXT_FOUND route={last_route} results_count={len(last_pos_results)} user_id={user_id}")
        
        # Check if follow-up is about availability/price of previous POS results
        if last_route == "POS_LIVE" and last_pos_results:
            # Check if question is about availability/price
            text_lower = text.lower()
            is_availability = any(kw in text_lower or kw in text for kw in ["متوفر", "متوفرة", "available", "stock"])
            is_price = any(kw in text_lower or kw in text for kw in ["سعر", "ثمن", "price", "cost", "how much"])
            
            if is_availability or is_price:
                # Summarize availability/price for top results
                if len(last_pos_results) == 1:
                    # Single product
                    product = last_pos_results[0]
                    if language == "ar":
                        status = "متوفر" if product.get("available") else "غير متوفر"
                        answer = f"{product.get('name', '')}: {product.get('price', 0):.2f} ({status})"
                    else:
                        status = "Available" if product.get("available") else "Unavailable"
                        answer = f"{product.get('name', '')}: {product.get('price', 0):.2f} ({status})"
                    
                    return {
                        "answer": answer,
                        "data_source": "POS_LIVE",
                        "products": [product],
                        "confidence_note": None
                    }
                else:
                    # Multiple products - show list
                    if language == "ar":
                        lines = ["المنتجات السابقة:"]
                        for i, p in enumerate(last_pos_results[:5], 1):
                            status = "متوفر" if p.get("available") else "غير متوفر"
                            lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f} ({status})")
                        answer = "\n".join(lines)
                    else:
                        lines = ["Previous products:"]
                        for i, p in enumerate(last_pos_results[:5], 1):
                            status = "Available" if p.get("available") else "Unavailable"
                            lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f} ({status})")
                        answer = "\n".join(lines)
                    
                    return {
                        "answer": answer,
                        "data_source": "POS_LIVE",
                        "products": last_pos_results[:5],
                        "confidence_note": None
                    }
        
        # If context has entities but no POS results, try searching for entities
        last_entities = context.get("last_entities", [])
        if last_entities:
            # Search for each entity
            results = []
            for entity in last_entities[:3]:  # Limit to 3 entities
                try:
                    search_result = await self.pos_client.search_products(query=entity, limit=1, trace_id=trace_id)
                    items = search_result.get("items", [])
                    if items:
                        results.extend(items)
                except:
                    continue
            
            if results:
                # Format results
                if language == "ar":
                    lines = ["المنتجات المتعلقة:"]
                    for p in results[:5]:
                        status = "متوفر" if p.get("available") else "غير متوفر"
                        lines.append(f"- {p.get('name', '')} - {p.get('price', 0):.2f} ({status})")
                    answer = "\n".join(lines)
                else:
                    lines = ["Related products:"]
                    for p in results[:5]:
                        status = "Available" if p.get("available") else "Unavailable"
                        lines.append(f"- {p.get('name', '')} - {p.get('price', 0):.2f} ({status})")
                    answer = "\n".join(lines)
                
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": results[:5],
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
    
    async def _answer_pos_live(self, user_text: str, language: str, limit: int = 10, request: Optional[Request] = None) -> Dict[str, Any]:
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
        if not self.pos_client:
            self.logger.error("POS client not configured")
            if language == "ar":
                answer = "عذراً، خدمة البحث عن المنتجات غير متاحة حالياً."
            else:
                answer = "Sorry, product search service is currently unavailable."
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": "POS client not configured"
            }
        
        trace_id = self._get_trace_id(request)
        
        # Step 1: Parse user message with strict LLM parser
        parser_start = time()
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
        
        # Step 2: Guardrails - if intent is POS-related but product_query is empty, return clarification
        pos_intents = {PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP}
        if intent in pos_intents and (not product_query or product_query.strip() == ""):
            self.logger.warning(f"[TRACE {trace_id}] BRANCH=clarification reason='intent_{intent}_but_empty_query'")
            if language == "ar":
                answer = "اكتب اسم المنتج أو جزء منه (مثال: milk / حليب) أو اكتب الباركود."
            else:
                answer = "Please type the product name (e.g., milk) or barcode."
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": "Need product name"
            }
        
        # Step 3: If intent is UNKNOWN or product_query is empty, return clarification
        if intent == UNKNOWN or not product_query or product_query.strip() == "":
            self.logger.warning(f"[TRACE {trace_id}] BRANCH=clarification reason='intent_UNKNOWN_or_empty_query'")
            if language == "ar":
                answer = "اكتب اسم المنتج أو جزء منه (مثال: milk / حليب) أو اكتب الباركود."
            else:
                answer = "Please type the product name (e.g., milk) or barcode."
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": "Need product name"
            }
        
        # Step 4: Search products using extracted query (NOT the full user sentence)
        try:
            # Validate product_query before calling POS
            if not product_query or not isinstance(product_query, str) or not product_query.strip():
                self.logger.error(f"Invalid product_query before POS call: type={type(product_query)}, value='{product_query}'")
                if language == "ar":
                    answer = "عذراً، حدث خطأ في استخراج اسم المنتج. يرجى المحاولة مرة أخرى."
                else:
                    answer = "Sorry, there was an error extracting the product name. Please try again."
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": [],
                    "confidence_note": "Invalid product query"
                }
            
            pos_start = time()
            self.logger.info(f"[TRACE {trace_id}] POS_SEARCH_START query='{product_query}' limit={limit}")
            search_result = await self.pos_client.search_products(query=product_query, limit=limit, trace_id=trace_id)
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
                                    alt_search_result = await self.pos_client.search_products(
                                        query=alt_query,
                                        limit=limit,
                                        trace_id=trace_id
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
            if total == 1 or len(items) == 1:
                # Single product match
                self.logger.info(f"[TRACE {trace_id}] BRANCH=single_match product_id={items[0].get('id', 'unknown')}")
                product = items[0]
                answer = format_single_match_response(language, product)
                rescue_note = confidence_note_rescue if 'confidence_note_rescue' in locals() and confidence_note_rescue else None
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": [product],
                    "confidence_note": rescue_note
                }
            
            elif total > 1:
                # Multiple products - show top 5
                self.logger.info(f"[TRACE {trace_id}] BRANCH=multiple_matches total={total} showing_top=5")
                top_products = items[:5]
                answer = format_multiple_matches_response(language, top_products)
                rescue_note = confidence_note_rescue if 'confidence_note_rescue' in locals() and confidence_note_rescue else None
                return {
                    "answer": answer,
                    "data_source": "POS_LIVE",
                    "products": top_products,
                    "confidence_note": rescue_note if rescue_note else get_confidence_note(language, total)
                }
        
        except PosApiError as e:
            error_msg = str(e)
            self.logger.error(f"[TRACE {trace_id}] POS_FAIL error='{error_msg}'")
            
            # Provide more specific error messages based on error type
            if "Failed to connect" in error_msg:
                if language == "ar":
                    answer = "عذراً، لا يمكن الوصول إلى خدمة المنتجات. يرجى التحقق من الاتصال بالإنترنت والمحاولة لاحقاً."
                else:
                    answer = "Sorry, unable to reach the product service. Please check your internet connection and try again later."
            elif "timed out" in error_msg.lower():
                if language == "ar":
                    answer = "عذراً، انتهت مهلة الاتصال بخدمة المنتجات. يرجى المحاولة لاحقاً."
                else:
                    answer = "Sorry, the product service request timed out. Please try again later."
            elif "HTTP" in error_msg:
                if language == "ar":
                    answer = "عذراً، حدث خطأ في خدمة المنتجات. يرجى المحاولة لاحقاً."
                else:
                    answer = "Sorry, the product service returned an error. Please try again later."
            else:
                if language == "ar":
                    answer = "عذراً، حدث خطأ في الاتصال بخدمة المنتجات. يرجى المحاولة لاحقاً."
                else:
                    answer = "Sorry, there was an error connecting to the product service. Please try again later."
            
            return {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": f"POS API error: {error_msg}"
            }
        except Exception as e:
            self.logger.exception(f"[TRACE {trace_id}] POS_UNEXPECTED_ERROR error_type={type(e).__name__} error='{str(e)[:200]}'")
            if language == "ar":
                answer = "عذراً، حدث خطأ غير متوقع. يرجى المحاولة لاحقاً."
            else:
                answer = "Sorry, an unexpected error occurred. Please try again later."
            result = {
                "answer": answer,
                "data_source": "POS_LIVE",
                "products": [],
                "confidence_note": f"Unexpected error: {str(e)}"
            }
            self.logger.info(f"[TRACE {trace_id}] RESP data_source=POS_LIVE products_count=0 has_confidence_note=true")
            return result
    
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
        
        return {
            "answer": answer or "",
            "data_source": "RAG_DOCS",
            "products": [],
            "confidence_note": None,
            "full_prompt": full_prompt,
            "chat_history": chat_history
        }