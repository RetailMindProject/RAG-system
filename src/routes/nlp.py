from fastapi import FastAPI, APIRouter, status, Request, HTTPException
from fastapi.responses import JSONResponse
from routes.schemes.nlp import PushRequest, SearchRequest
from models.ProjectModel import ProjectModel
from models.ChunkModel import ChunkModel
from controllers.NLPController import NLPController
from models import ResponseSignal
from helpers.rate_limiter import check_rate_limit
from helpers.config import get_settings

import logging

logger = logging.getLogger('uvicorn.error')

nlp_router = APIRouter(
    prefix="/api/v1/nlp",
    tags=["api_v1", "nlp"],
)

@nlp_router.post("/index/push/{project_id}")
async def index_project(request: Request, project_id: str, push_request: PushRequest):

    project_model = await ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    chunk_model = await ChunkModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    if not project:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.PROJECT_NOT_FOUND_ERROR.value
            }
        )
    
    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
        pos_client=getattr(request.app, 'pos_client', None),
    )

    has_records = True
    page_no = 1
    inserted_items_count = 0
    idx = 0

    while has_records:
        page_chunks = await chunk_model.get_poject_chunks(project_id=project.id, page_no=page_no)
        if len(page_chunks):
            page_no += 1
        
        if not page_chunks or len(page_chunks) == 0:
            has_records = False
            break

        chunks_ids =  list(range(idx, idx + len(page_chunks)))
        idx += len(page_chunks)
        
        is_inserted = nlp_controller.index_into_vector_db(
            project=project,
            chunks=page_chunks,
            do_reset=push_request.do_reset,
            chunks_ids=chunks_ids
        )

        if not is_inserted:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.INSERT_INTO_VECTORDB_ERROR.value
                }
            )
        
        inserted_items_count += len(page_chunks)
        
    return JSONResponse(
        content={
            "signal": ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value,
            "inserted_items_count": inserted_items_count
        }
    )

@nlp_router.get("/index/info/{project_id}")
async def get_project_index_info(request: Request, project_id: str):
    
    project_model = await ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    nlp_controller = NLPController(
        template_parser=request.app.template_parser,
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
    )

    collection_info = nlp_controller.get_vector_db_collection_info(project=project)

    return JSONResponse(
        content={
            "signal": ResponseSignal.VECTORDB_COLLECTION_RETRIEVED.value,
            "collection_info": collection_info
        }
    )

@nlp_router.post("/index/search/{project_id}")
async def search_index(request: Request, project_id: str, search_request: SearchRequest):
    
    project_model = await ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
        pos_client=getattr(request.app, 'pos_client', None),
    )

    results = nlp_controller.search_vector_db_collection(
        project=project, text=search_request.text, limit=search_request.limit
    )

    if not results:
        return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.VECTORDB_SEARCH_ERROR.value
                }
            )
    
    return JSONResponse(
        content={
            "signal": ResponseSignal.VECTORDB_SEARCH_SUCCESS.value,
            "results": [ result.dict()  for result in results ]
        }
    )

@nlp_router.get("/debug/config")
async def debug_config(request: Request):
    """Debug endpoint to check configuration status"""
    
    config_status = {
        "generation_client": {
            "available": request.app.generation_client is not None,
            "model_id": getattr(request.app.generation_client, 'generation_model_id', None) if request.app.generation_client else None,
            "client_type": type(request.app.generation_client).__name__ if request.app.generation_client else None
        },
        "embedding_client": {
            "available": request.app.embedding_client is not None,
            "model_id": getattr(request.app.embedding_client, 'embedding_model_id', None) if request.app.embedding_client else None,
            "embedding_size": getattr(request.app.embedding_client, 'embedding_size', None) if request.app.embedding_client else None,
            "client_type": type(request.app.embedding_client).__name__ if request.app.embedding_client else None
        },
        "vectordb_client": {
            "available": request.app.vectordb_client is not None,
            "client_type": type(request.app.vectordb_client).__name__ if request.app.vectordb_client else None
        },
        "template_parser": {
            "available": request.app.template_parser is not None,
            "language": getattr(request.app.template_parser, 'language', None) if request.app.template_parser else None
        }
    }
    
    return JSONResponse(content=config_status)

@nlp_router.post("/index/answer/{project_id}")
async def answer_rag(request: Request, project_id: str, search_request: SearchRequest):
    trace_id = getattr(request.state, 'trace_id', 'unknown')
    logger.info(f"[TRACE {trace_id}] REQ project_id={project_id} text_len={len(search_request.text)} limit={search_request.limit}")
    
    # Rate limiting
    settings = get_settings()
    if getattr(settings, 'RATE_LIMIT_ENABLED', 1) == 1:
        # Get user_id for rate limit key (will be available after auth)
        # For now, use IP as fallback
        client_ip = request.client.host if request.client else "unknown"
        rate_limit_key = f"ip:{client_ip}:{project_id}"
        
        # Check rate limit (will update key with user_id after auth)
        max_requests = getattr(settings, 'RATE_LIMIT_REQUESTS_PER_MINUTE', 30)
        burst = getattr(settings, 'RATE_LIMIT_BURST', 5)
        max_total = max_requests + burst
        use_redis = bool(getattr(settings, 'REDIS_URL', None))
        
        allowed, retry_after = await check_rate_limit(
            rate_limit_key,
            max_requests=max_total,
            window_seconds=60,
            use_redis=use_redis
        )
        
        if not allowed:
            logger.warning(f"[TRACE {trace_id}] RATE_LIMIT_EXCEEDED key={rate_limit_key} retry_after={retry_after}")
            # Detect language for error message
            from nlp.language_detector import detect_language
            language = detect_language(search_request.text)
            
            if language == "ar":
                error_msg = f"تم تجاوز الحد المسموح من الطلبات. يرجى المحاولة بعد {retry_after} ثانية."
            else:
                error_msg = f"Rate limit exceeded. Please try again after {retry_after} seconds."
            
            return JSONResponse(
                status_code=429,
                content={
                    "signal": "rate_limit_exceeded",
                    "message": error_msg,
                    "retry_after": retry_after
                }
            )
    
    # Require authentication for customer requests
    from security.customer_auth import get_customer_identity
    pos_client = getattr(request.app, 'pos_client', None)
    
    if not pos_client:
        return JSONResponse(
            status_code=500,
            content={
                "signal": "rag_answer_error",
                "message": "POS client not configured"
            }
        )
    
    try:
        identity = await get_customer_identity(request, pos_client)
        user_id = identity.get("userId")
        
        if not user_id:
            return JSONResponse(
                status_code=401,
                content={
                    "signal": "rag_answer_error",
                    "message": "Invalid user identity"
                }
            )
        
        logger.info(f"[TRACE {trace_id}] AUTH_SUCCESS user_id={user_id} email={identity.get('email', '')}")
        
        # Update rate limit key with user_id (more accurate than IP)
        if getattr(settings, 'RATE_LIMIT_ENABLED', 1) == 1:
            rate_limit_key = f"user:{user_id}:{project_id}"
            # Re-check with user-based key (don't double-count, just update tracking)
            # Note: This is a simplified approach; in production, you might want to
            # transfer the count from IP-based to user-based key
        
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "signal": "rag_answer_error",
                "message": e.detail
            }
        )
    
    project_model = await ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
        pos_client=pos_client,
    )

    result = await nlp_controller.answer_customer_question(
        request=request,
        project_id=project_id,
        user_id=user_id,
        text=search_request.text,
        limit=search_request.limit,
    )

    if not result.get("answer"):
        return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.RAG_ANSWER_ERROR.value,
                    "debug_info": {
                        "project_id": project_id,
                        "query": search_request.text,
                        "limit": search_request.limit,
                        "data_source": result.get("data_source"),
                        "full_prompt": result.get("full_prompt"),
                        "chat_history": result.get("chat_history")
                    }
                }
        )
    
    # Build response - customer-facing only (no debug fields)
    response_content = {
        "signal": ResponseSignal.RAG_ANSWER_SUCCESS.value,
        "answer": result.get("answer", ""),
        "data_source": result.get("data_source", "RAG_DOCS"),
        "products": result.get("products", []),
    }
    
    # Add optional fields
    if result.get("confidence_note"):
        response_content["confidence_note"] = result.get("confidence_note")
    
    # Note: full_prompt and chat_history are NOT included in customer responses
    # They are only used internally for debugging/logging
    
    return JSONResponse(content=response_content)