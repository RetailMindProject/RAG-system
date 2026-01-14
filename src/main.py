from fastapi import FastAPI, Request
from routes import base, data, nlp, debug
from motor.motor_asyncio import AsyncIOMotorClient
from helpers.config import get_settings
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.llm.templates.template_parser import TemplateParser
from integrations.pos_client import PosClient
from middleware.trace_middleware import TraceMiddleware

app = FastAPI()

# Add trace ID middleware
app.add_middleware(TraceMiddleware)

async def startup_span():
    settings = get_settings()
    app.mongo_conn = AsyncIOMotorClient(settings.MONGODB_URL)
    app.db_client = app.mongo_conn[settings.MONGODB_DATABASE]

    llm_provider_factory = LLMProviderFactory(settings)
    vectordb_provider_factory = VectorDBProviderFactory(settings)

    # generation client
    app.generation_client = llm_provider_factory.create(provider=settings.GENERATION_BACKEND)
    app.generation_client.set_generation_model(model_id = settings.GENERATION_MODEL_ID)

    # embedding client
    app.embedding_client = llm_provider_factory.create(provider=settings.EMBEDDING_BACKEND)
    app.embedding_client.set_embedding_model(model_id=settings.EMBEDDING_MODEL_ID,
                                             embedding_size=settings.EMBEDDING_MODEL_SIZE)
    
    # vector db client
    app.vectordb_client = vectordb_provider_factory.create(
        provider=settings.VECTOR_DB_BACKEND
    )
    app.vectordb_client.connect()

    app.template_parser = TemplateParser(
        language=settings.PRIMARY_LANG,
        default_language=settings.DEFAULT_LANG,
    )

    # POS client (optional - only if POS_BASE_URL is configured)
    if settings.POS_BASE_URL:
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"Initializing POS client with URL: {settings.POS_BASE_URL}")
        app.pos_client = PosClient(
            base_url=settings.POS_BASE_URL,
            api_key=getattr(settings, "POS_API_KEY", None),
            timeout=getattr(settings, "POS_TIMEOUT_SECONDS", 5.0)
        )
    else:
        app.pos_client = None
        import logging
        logger = logging.getLogger(__name__)
        logger.info("POS client not initialized (POS_BASE_URL not configured)")


async def shutdown_span():
    app.mongo_conn.close()
    app.vectordb_client.disconnect()
    # Close POS client if configured
    if hasattr(app, 'pos_client') and app.pos_client:
        await app.pos_client.close()

app.on_event("startup")(startup_span)
app.on_event("shutdown")(shutdown_span)

app.include_router(base.base_router)
app.include_router(data.data_router)
app.include_router(nlp.nlp_router)
app.include_router(debug.debug_router)