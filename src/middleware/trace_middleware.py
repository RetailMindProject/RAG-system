"""
Request trace ID middleware for end-to-end debugging.
"""
import uuid
import time
import logging
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp


logger = logging.getLogger(__name__)


class TraceMiddleware(BaseHTTPMiddleware):
    """Middleware to add trace ID to all requests."""
    
    async def dispatch(self, request: Request, call_next):
        # Generate trace ID
        trace_id = uuid.uuid4().hex[:12]
        request.state.trace_id = trace_id
        
        # Log request start
        start_time = time.time()
        client_ip = request.client.host if request.client else "unknown"
        path = request.url.path
        method = request.method
        
        # Log request body size if available
        body_size = 0
        if hasattr(request, '_body'):
            body_size = len(request._body) if request._body else 0
        
        logger.info(f"[TRACE {trace_id}] IN  {method} {path} client_ip={client_ip} body_size={body_size}")
        
        # Process request
        try:
            response = await call_next(request)
            
            # Calculate duration
            duration_ms = (time.time() - start_time) * 1000
            
            # Add trace ID to response header
            response.headers["X-Debug-Trace-ID"] = trace_id
            
            # Log response
            status_code = response.status_code
            logger.info(f"[TRACE {trace_id}] OUT status={status_code} duration_ms={duration_ms:.1f}")
            
            return response
            
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error(f"[TRACE {trace_id}] ERROR duration_ms={duration_ms:.1f} exception={type(e).__name__}: {str(e)[:200]}")
            raise

